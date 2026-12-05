"""Affine INT8 quantization written out by hand.

Affine quantization maps a real value x to an integer q with two numbers:

    q = clamp(round(x / scale) + zero_point, qmin, qmax)
    x_hat = (q - zero_point) * scale            (dequantize)

* ``scale`` is the size of one integer step in real units: the real range
  [min, max] is spread over the qmax - qmin steps of the integer range.
* ``zero_point`` is the integer that represents real 0.0. Making 0.0 exactly
  representable matters because zeros are everywhere (padding, ReLU outputs),
  and an error there would bias every sum they enter.

Asymmetric (affine) mode uses the real min and max, so a range like
[0, 6] (after ReLU) uses all 256 levels. Symmetric mode forces
zero_point = 0 and uses the range [-amax, amax]; that wastes some levels on a
lopsided range, but makes the integer matrix multiply cheaper because no
zero-point correction terms are needed. Weights are usually symmetric,
activations affine; this is exactly what the x86 quantizer used in M3 does.

Per-tensor: one (scale, zero_point) for the whole tensor. Per-channel: one
pair per output channel (one slice along ``axis``). Weight channels can have
very different ranges; with one shared scale, small-range channels would be
squeezed into a handful of integer levels.

The formulas follow PyTorch's observers and reference ops so the results can
be compared bit for bit (``tests/test_affine.py``). Two details matter for
bit-exactness: the range is first widened to include 0, and the input is
multiplied by ``1 / scale`` (as PyTorch does) rather than divided by
``scale``; the two can round differently in rare cases.
"""

from __future__ import annotations

import torch

INT8 = (-128, 127)
UINT8 = (0, 255)
FP32_EPS = torch.finfo(torch.float32).eps


def _qparams(min_val: torch.Tensor, max_val: torch.Tensor, qmin: int, qmax: int,
             symmetric: bool, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    min_neg = torch.clamp(min_val, max=0.0)  # widen the range to include 0
    max_pos = torch.clamp(max_val, min=0.0)
    if symmetric:
        amax = torch.maximum(-min_neg, max_pos)
        scale = amax / ((qmax - qmin) / 2)
        scale = torch.clamp(scale, min=eps)
        zero_point = torch.zeros_like(scale, dtype=torch.int64)
        if qmin >= 0:  # unsigned symmetric: centre of the range represents 0
            zero_point += (qmin + qmax + 1) // 2
    else:
        scale = (max_pos - min_neg) / (qmax - qmin)
        scale = torch.clamp(scale, min=eps)
        zero_point = qmin - torch.round(min_neg / scale).to(torch.int64)
        zero_point = torch.clamp(zero_point, qmin, qmax)
    return scale.to(torch.float32), zero_point


def qparams_per_tensor(x: torch.Tensor, qrange=INT8, symmetric: bool = False,
                       eps: float = FP32_EPS) -> tuple[torch.Tensor, torch.Tensor]:
    """Scale and zero point (0-d tensors) from the tensor's min and max."""
    return _qparams(x.min(), x.max(), *qrange, symmetric, eps)


def qparams_per_channel(x: torch.Tensor, axis: int = 0, qrange=INT8, symmetric: bool = True,
                        eps: float = FP32_EPS) -> tuple[torch.Tensor, torch.Tensor]:
    """One scale and zero point per slice along ``axis`` (1-d tensors)."""
    flat = x.transpose(0, axis).reshape(x.shape[axis], -1)
    return _qparams(flat.min(dim=1).values, flat.max(dim=1).values, *qrange, symmetric, eps)


def _broadcast(p: torch.Tensor, x: torch.Tensor, axis: int | None) -> torch.Tensor:
    if axis is None or p.dim() == 0:
        return p
    shape = [1] * x.dim()
    shape[axis] = -1
    return p.reshape(shape)


def quantize(x: torch.Tensor, scale: torch.Tensor, zero_point: torch.Tensor, qrange=INT8,
             axis: int | None = None, dtype: torch.dtype = torch.int8) -> torch.Tensor:
    """q = clamp(round(x * (1 / scale)) + zero_point, qmin, qmax).

    ``torch.round`` rounds halves to even, like PyTorch's kernels."""
    qmin, qmax = qrange
    s = _broadcast(torch.as_tensor(scale, dtype=torch.float32), x, axis)
    z = _broadcast(torch.as_tensor(zero_point), x, axis)
    q = torch.round(x * (1.0 / s)) + z
    return torch.clamp(q, qmin, qmax).to(dtype)


def dequantize(q: torch.Tensor, scale: torch.Tensor, zero_point: torch.Tensor,
               axis: int | None = None) -> torch.Tensor:
    """x_hat = (q - zero_point) * scale."""
    s = _broadcast(torch.as_tensor(scale, dtype=torch.float32), q, axis)
    z = _broadcast(torch.as_tensor(zero_point), q, axis)
    return (q.to(torch.int32) - z).to(torch.float32) * s
