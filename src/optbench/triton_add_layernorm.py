"""M6 (optional, GPU): the same fused add + LayerNorm as a Triton kernel.

One Triton program handles one row: it loads the row of x and of residual
once, keeps the sum in registers, computes mean and variance there, and
writes y once. Memory traffic is the minimum 3N values, the same argument as
the C++ version in M5.

Correctness is tested on CPU with Triton's interpreter
(``TRITON_INTERPRET=1``, see ``tests/test_triton_kernel.py``), which checks
the kernel's logic but says nothing about GPU speed. Speed has to be measured
on a real GPU with ``notebooks/m6_triton_colab.ipynb``.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _add_layernorm_kernel(X, R, W, B, Y, stride, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(R + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    s = x + r
    mean = tl.sum(s, axis=0) / N
    d = tl.where(mask, s - mean, 0.0)          # padding lanes must not count
    var = tl.sum(d * d, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(W + cols, mask=mask, other=0.0)
    b = tl.load(B + cols, mask=mask, other=0.0)
    tl.store(Y + row * stride + cols, d * rstd * w + b, mask=mask)


def triton_add_layernorm(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor,
                         bias: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """LayerNorm(x + residual) * weight + bias over the last dimension (float32)."""
    assert x.shape == residual.shape and x.dtype == torch.float32
    n = x.shape[-1]
    x2 = x.contiguous().view(-1, n)
    r2 = residual.contiguous().view(-1, n)
    y = torch.empty_like(x2)
    block = triton.next_power_of_2(n)
    _add_layernorm_kernel[(x2.shape[0],)](x2, r2, weight.contiguous(), bias.contiguous(), y,
                                          x2.stride(0), n, eps, BLOCK=block)
    return y.view(x.shape)
