"""PTQ pipeline tests on a random-weight ResNet-18 (no downloads needed)."""

import pytest
import torch
from torchvision.models import resnet18

from optbench import affine as aq
from optbench import ptq

qd = torch.ops.quantized_decomposed


@pytest.fixture(scope="module")
def fp32_model():
    torch.manual_seed(0)
    return resnet18(weights=None).eval()


@pytest.fixture(scope="module")
def calib():
    return torch.randn(8, 3, 64, 64, generator=torch.Generator().manual_seed(0))


@pytest.fixture(scope="module")
def int8_model(fp32_model, calib):
    return ptq.static_int8_resnet(fp32_model, calib, calib_batch=4)


def test_split_shared_relus_is_numerically_identical(fp32_model, calib):
    import copy

    split = ptq.split_shared_relus(copy.deepcopy(fp32_model))
    with torch.inference_mode():
        assert torch.equal(fp32_model(calib), split(calib))


def test_static_int8_stores_int8_weights_for_every_conv_and_linear(int8_model):
    int8_tensors = [v for v in int8_model.state_dict().values() if v.dtype == torch.int8]
    assert len(int8_tensors) == 21  # 20 convolutions + 1 fully connected layer


def test_unused_fp32_weights_are_dropped(fp32_model, int8_model):
    leftover = [k for k, v in int8_model.state_dict().items()
                if v.dtype == torch.float32 and v.dim() == 4]
    assert leftover == []  # no 4-D FP32 conv weights remain
    assert ptq.model_size_mb(int8_model) < ptq.model_size_mb(fp32_model) / 3


def test_static_int8_output_is_close_to_fp32(fp32_model, int8_model, calib):
    int8_model.eval()  # must be allowed: the harness calls it on every model
    with torch.inference_mode():
        ref, out = fp32_model(calib), int8_model(calib)
    rel = (out - ref).norm() / ref.norm()
    assert rel < 0.1


def test_hand_quantizer_reproduces_int8_weights_inside_converted_model(fp32_model, int8_model):
    """The fc layer has no batch norm, so its weight is quantized unchanged.
    Find its INT8 tensor and scales in the converted graph and check that the
    hand-written per-channel quantizer gives exactly the same integers."""
    gm = int8_model
    node = next(n for n in gm.graph.nodes
                if n.target == qd.dequantize_per_channel.default
                and n.args[0].op == "get_attr"
                and tuple(getattr(gm, n.args[0].target).shape) == (1000, 512))
    w_int8 = getattr(gm, node.args[0].target)
    scale = getattr(gm, node.args[1].target)
    w = fp32_model.fc.weight.detach()
    my_scale, my_zp = aq.qparams_per_channel(w, axis=0, symmetric=True, eps=2 ** -12)
    assert torch.equal(my_scale, scale.to(torch.float32))
    assert torch.equal(aq.quantize(w, my_scale, my_zp, aq.INT8, axis=0), w_int8)


def test_dynamic_int8_converts_linear_layers():
    torch.manual_seed(0)
    mlp = torch.nn.Sequential(torch.nn.Linear(64, 256), torch.nn.GELU(), torch.nn.Linear(256, 8)).eval()
    q = ptq.dynamic_int8(mlp)
    assert type(mlp[0].weight) is torch.nn.Parameter  # original untouched
    assert type(q[0].weight).__name__ == "Int8Tensor"
    x = torch.randn(4, 64)
    with torch.inference_mode():
        rel = (q(x) - mlp(x)).norm() / mlp(x).norm()
    assert rel < 0.05
    assert ptq.model_size_mb(q) < ptq.model_size_mb(mlp) / 2


def test_isa_log_parser():
    from optbench.isa_check import parse

    log = "\n".join([
        "MARKER a",
        "onednn_verbose,v1,primitive,exec,cpu,convolution,brg_conv_fwd:avx512_core,forward,x",
        "onednn_verbose,v1,primitive,exec,cpu,convolution,brg_conv_fwd:avx512_core,forward,x",
        "onednn_verbose,v1,primitive,create:cache_miss,cpu,convolution,brg_conv_fwd:avx512_core,x",
        "MARKER b",
        "onednn_verbose,v1,primitive,exec,cpu,matmul,brg_matmul:avx10_1_512_amx,forward,x",
        "onednn_verbose,v1,primitive,exec,cpu,reorder,simple:any,undef,x",
        "MARKER end",
    ])
    out = parse(log)
    assert out["a"] == {("convolution", "brg_conv_fwd:avx512_core"): 2}
    assert out["b"] == {("matmul", "brg_matmul:avx10_1_512_amx"): 1}
