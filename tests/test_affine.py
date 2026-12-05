"""The hand-written quantizer must agree with PyTorch / torchao bit for bit."""

import pytest
import torch
from torchao.quantization import MappingType, choose_qparams_affine, dequantize_affine, quantize_affine
from torchao.quantization.pt2e import MinMaxObserver, PerChannelMinMaxObserver

from optbench import affine as aq

qd = torch.ops.quantized_decomposed
X86_EPS = 2 ** -12  # eps used by the x86 quantizer config in torchao 0.18


@pytest.fixture
def x():
    g = torch.Generator().manual_seed(0)
    return torch.randn(64, 37, generator=g) * 3 + 0.7


@pytest.fixture
def w():
    """Conv-weight-shaped tensor whose output channels have very different ranges."""
    g = torch.Generator().manual_seed(1)
    return torch.randn(16, 8, 3, 3, generator=g) * torch.logspace(-2, 1, 16).reshape(16, 1, 1, 1)


# ---------------------------------------------------- scale and zero point

@pytest.mark.parametrize("dtype,qrange", [(torch.qint8, aq.INT8), (torch.quint8, aq.UINT8)])
def test_per_tensor_affine_qparams_match_observer(x, dtype, qrange):
    obs = MinMaxObserver(dtype=dtype, qscheme=torch.per_tensor_affine)
    obs(x)
    ref_scale, ref_zp = obs.calculate_qparams()
    scale, zp = aq.qparams_per_tensor(x, qrange, symmetric=False)
    assert scale.item() == ref_scale.item()
    assert zp.item() == ref_zp.item()


def test_per_tensor_symmetric_qparams_match_observer(x):
    obs = MinMaxObserver(dtype=torch.qint8, qscheme=torch.per_tensor_symmetric)
    obs(x)
    ref_scale, ref_zp = obs.calculate_qparams()
    scale, zp = aq.qparams_per_tensor(x, aq.INT8, symmetric=True)
    assert scale.item() == ref_scale.item() and zp.item() == ref_zp.item() == 0


def test_per_channel_symmetric_qparams_match_x86_weight_observer(w):
    obs = PerChannelMinMaxObserver(ch_axis=0, dtype=torch.qint8,
                                   qscheme=torch.per_channel_symmetric, eps=X86_EPS)
    obs(w)
    ref_scale, ref_zp = obs.calculate_qparams()
    scale, zp = aq.qparams_per_channel(w, axis=0, qrange=aq.INT8, symmetric=True, eps=X86_EPS)
    assert torch.equal(scale, ref_scale.to(torch.float32))
    assert torch.equal(zp, ref_zp.to(torch.int64))


def test_qparams_match_torchao_choose_qparams_affine(x):
    scale, zp = aq.qparams_per_tensor(x, aq.INT8, symmetric=False)
    ref_scale, ref_zp = choose_qparams_affine(x, MappingType.ASYMMETRIC, x.shape, torch.int8,
                                              -128, 127, eps=aq.FP32_EPS)
    assert scale.item() == pytest.approx(ref_scale.item(), rel=1e-6)
    assert abs(zp.item() - ref_zp.item()) <= 1  # torchao rounds the zero point slightly differently


# ------------------------------------------------- quantize / dequantize

@pytest.mark.parametrize("qrange,dtype", [(aq.INT8, torch.int8), (aq.UINT8, torch.uint8)])
def test_quantize_per_tensor_bit_exact_vs_reference_op(x, qrange, dtype):
    scale, zp = aq.qparams_per_tensor(x, qrange)
    q = aq.quantize(x, scale, zp, qrange, dtype=dtype)
    ref = qd.quantize_per_tensor(x, scale.item(), int(zp), *qrange, dtype)
    assert q.dtype == ref.dtype and torch.equal(q, ref)
    assert torch.equal(aq.dequantize(q, scale, zp),
                       qd.dequantize_per_tensor(ref, scale.item(), int(zp), *qrange, dtype))


def test_quantize_per_channel_bit_exact_vs_reference_op(w):
    scale, zp = aq.qparams_per_channel(w, axis=0, eps=X86_EPS)
    q = aq.quantize(w, scale, zp, aq.INT8, axis=0)
    ref = qd.quantize_per_channel(w, scale, zp, 0, -128, 127, torch.int8)
    assert torch.equal(q, ref)
    assert torch.equal(aq.dequantize(q, scale, zp, axis=0),
                       qd.dequantize_per_channel(ref, scale, zp, 0, -128, 127, torch.int8))


def test_quantize_per_channel_on_other_axis(w):
    scale, zp = aq.qparams_per_channel(w, axis=1)
    q = aq.quantize(w, scale, zp, aq.INT8, axis=1)
    ref = qd.quantize_per_channel(w, scale, zp, 1, -128, 127, torch.int8)
    assert torch.equal(q, ref)


def test_quantize_matches_torchao_quantize_affine(w):
    scale, zp = aq.qparams_per_channel(w, axis=0)
    block = (1, *w.shape[1:])  # one block per output channel = per-channel
    ref = quantize_affine(w, block, scale.reshape(-1, 1, 1, 1), zp.reshape(-1, 1, 1, 1),
                          torch.int8, -128, 127)
    q = aq.quantize(w, scale, zp, aq.INT8, axis=0)
    assert torch.equal(q, ref)
    deq_ref = dequantize_affine(ref, block, scale.reshape(-1, 1, 1, 1), zp.reshape(-1, 1, 1, 1),
                                torch.int8, -128, 127)
    assert torch.allclose(aq.dequantize(q, scale, zp, axis=0), deq_ref, rtol=0, atol=1e-7)


# -------------------------------------------------------------- properties

def test_round_trip_error_is_at_most_half_a_step(x):
    scale, zp = aq.qparams_per_tensor(x)
    err = (aq.dequantize(aq.quantize(x, scale, zp), scale, zp) - x).abs()
    assert err.max() <= scale / 2 * (1 + 1e-5)


def test_zero_is_exactly_representable():
    t = torch.tensor([0.3, 1.7, 5.0])  # all positive: range is widened to include 0
    scale, zp = aq.qparams_per_tensor(t, aq.UINT8)
    assert zp.item() == 0
    q0 = aq.quantize(torch.tensor([0.0]), scale, zp, aq.UINT8, dtype=torch.uint8)
    assert aq.dequantize(q0, scale, zp).item() == 0.0


def test_out_of_range_values_are_clamped():
    scale, zp = torch.tensor(0.1), torch.tensor(0)
    q = aq.quantize(torch.tensor([-100.0, 100.0]), scale, zp, aq.INT8)
    assert q.tolist() == [-128, 127]


def test_per_channel_beats_per_tensor_when_channel_ranges_differ(w):
    """Channel 0 has a ~1000x smaller range than channel 15. With one shared scale it
    gets only a few integer levels; per-channel scales give it all 256."""
    s_t, z_t = aq.qparams_per_tensor(w, symmetric=True)
    s_c, z_c = aq.qparams_per_channel(w, axis=0, symmetric=True)
    q_t = aq.quantize(w, s_t, z_t)
    deq_t = aq.dequantize(q_t, s_t, z_t)
    deq_c = aq.dequantize(aq.quantize(w, s_c, z_c, axis=0), s_c, z_c, axis=0)
    def rel_err(d):  # error relative to each channel's own magnitude
        return ((d - w).flatten(1).norm(dim=1) / w.flatten(1).norm(dim=1))
    assert q_t[0].unique().numel() <= 5          # per-tensor: smallest channel is crushed
    assert rel_err(deq_t)[0] > 0.3
    assert rel_err(deq_c).max() < 0.02           # per-channel: every channel is fine
