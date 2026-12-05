import torch

from optbench import m4


def test_fused_kernel_names_are_extracted_and_deduplicated():
    code = """
cpp_fused_add_native_layer_norm_0 = async_compile.cpp_pybinding(...)
cpp_fused_add_native_layer_norm_1 = async_compile.cpp_pybinding(...)
cpp_fused_gelu_2 = async_compile.cpp_pybinding(...)
    cpp_fused_gelu_2(buf0, buf1)
"""
    assert m4.fused_kernels(code) == ["cpp_fused_add_native_layer_norm", "cpp_fused_gelu"]


def test_agreement_metrics():
    ref = torch.tensor([[1.0, -4.0], [2.0, 0.0]])
    out = ref + torch.tensor([[0.0, 0.002], [0.0, -0.001]])
    a = m4.agreement(ref, out)
    assert abs(a["max_abs"] - 0.002) < 1e-6
    assert abs(a["max_rel"] - 0.002 / 4.0) < 1e-6


def test_compiled_small_model_matches_eager_and_fuses():
    """Inductor should fuse bias-add + GELU + residual-add into generated code,
    and the result should match eager to float32 rounding."""
    torch.manual_seed(0)

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(32, 32)

        def forward(self, x):
            return torch.nn.functional.gelu(self.lin(x)) + x

    model = Block().eval()
    x = torch.randn(4, 32)
    torch._dynamo.reset()
    compiled = m4.compile_variant(model, freezing=False)
    code = m4.generated_code(compiled, (x,))
    assert any("gelu" in k for k in m4.fused_kernels(code))
    with torch.inference_mode():
        assert torch.allclose(compiled(x), model(x), rtol=1e-5, atol=1e-5)


def test_agreement_accepts_model_output_objects():
    class Out:
        def __init__(self, t):
            self.logits = t

    a = m4.agreement(Out(torch.ones(2, 2)), Out(torch.ones(2, 2) * 1.5))
    assert abs(a["max_abs"] - 0.5) < 1e-7


def test_library_calls_count_call_sites_only():
    code = """
        buf2 = extern_kernels.convolution(buf1, buf0, stride=(2, 2))
        assert_tensor_metadata(buf2, (8, 64), 'torch.ops.aten.convolution.default')
        extern_kernels.addmm(a, b, c, out=buf4)
        buf9 = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu.default(q, k, v)
"""
    assert m4.library_calls(code) == {"extern_kernels.convolution": 1, "extern_kernels.addmm": 1,
                                      "torch.ops.aten._scaled_dot_product_flash_attention_for_cpu.default": 1}
