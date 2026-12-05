"""The fused C++ operator must match unfused PyTorch.

Tolerance: atol = rtol = 1e-5 in float32. Both versions compute the same
formula but sum the row in a different order (the C++ loop is vectorised 16
lanes at a time), and float32 addition is not associative. With rows of a few
hundred values of order 1, reordering changes the mean and variance by a few
units of float32 rounding (machine epsilon is 1.2e-7), which shows up as
differences around 1e-6 in outputs of order 1. 1e-5 leaves headroom for that
and would still catch any real bug (a wrong eps, a missing bias, a biased
variance), which produce errors of 1e-3 or more.
"""

import pytest
import torch

from optbench import fused

TOL = dict(atol=1e-5, rtol=1e-5)


def _inputs(*shape, offset=0.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    h = shape[-1]
    return (torch.randn(*shape, generator=g) + offset, torch.randn(*shape, generator=g),
            1 + 0.1 * torch.randn(h, generator=g), 0.1 * torch.randn(h, generator=g))


@pytest.mark.parametrize("shape", [(1, 768), (64, 768), (2, 128, 768), (5, 37), (3, 1)])
def test_matches_unfused(shape):
    x, r, w, b = _inputs(*shape)
    assert torch.allclose(fused.fused_add_layernorm(x, r, w, b),
                          fused.unfused_add_layernorm(x, r, w, b), **TOL)


def test_large_mean_offset_is_still_accurate():
    """A two-pass variance must not lose precision when the mean is large."""
    x, r, w, b = _inputs(16, 768, offset=1000.0)
    ref = torch.nn.functional.layer_norm(x.double() + r.double(), (768,), w.double(), b.double(), 1e-12)
    err_fused = (fused.fused_add_layernorm(x, r, w, b).double() - ref).abs().max()
    err_torch = (fused.unfused_add_layernorm(x, r, w, b).double() - ref).abs().max()
    assert err_fused < 1e-3 and err_fused <= 4 * err_torch + 1e-6


def test_error_vs_float64_is_comparable_to_pytorch():
    x, r, w, b = _inputs(256, 768)
    ref = torch.nn.functional.layer_norm(x.double() + r.double(), (768,), w.double(), b.double(), 1e-12)
    err_fused = (fused.fused_add_layernorm(x, r, w, b).double() - ref).abs().max()
    err_torch = (fused.unfused_add_layernorm(x, r, w, b).double() - ref).abs().max()
    assert err_fused <= 4 * err_torch + 1e-6


def test_non_contiguous_input():
    x, r, w, b = _inputs(768, 32)
    xt, rt = x.t(), r.t()  # (32, 768), not contiguous
    w, b = torch.ones(768), torch.zeros(768)
    assert torch.allclose(fused.fused_add_layernorm(xt, rt, w, b),
                          fused.unfused_add_layernorm(xt, rt, w, b), **TOL)


def test_result_does_not_depend_on_thread_count():
    x, r, w, b = _inputs(512, 768)
    before = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        one = fused.fused_add_layernorm(x, r, w, b)
        torch.set_num_threads(4)
        four = fused.fused_add_layernorm(x, r, w, b)
    finally:
        torch.set_num_threads(before)
    assert torch.equal(one, four)  # each row is computed by one thread, same order


def test_rejects_bad_inputs():
    x, r, w, b = _inputs(4, 8)
    with pytest.raises(RuntimeError, match="same shape"):
        fused.fused_add_layernorm(x, r[:2], w, b)
    with pytest.raises(RuntimeError, match="float32"):
        fused.fused_add_layernorm(x.double(), r.double(), w.double(), b.double())
    with pytest.raises(RuntimeError, match="weight"):
        fused.fused_add_layernorm(x, r, w[:4], b)


def test_matches_distilbert_layernorm_module():
    """Same result as the actual nn.LayerNorm configuration DistilBERT uses (eps=1e-12)."""
    torch.manual_seed(0)
    ln = torch.nn.LayerNorm(768, eps=1e-12)
    with torch.no_grad():
        ln.weight.mul_(1.1).add_(0.01)
        ln.bias.add_(0.02)
    x, r, _, _ = _inputs(4, 128, 768)
    with torch.inference_mode():
        assert torch.allclose(fused.fused_add_layernorm(x, r, ln.weight, ln.bias, ln.eps), ln(x + r), **TOL)


def test_kernel_really_runs_on_several_threads():
    """Regression test for the first version, built without -fopenmp, where
    at::parallel_for silently ran everything on one thread."""
    before = torch.get_num_threads()
    try:
        torch.set_num_threads(4)
        assert fused.load().threads_used(4096) == min(4, torch.get_num_threads())
    finally:
        torch.set_num_threads(before)
