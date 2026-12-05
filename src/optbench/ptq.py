"""Post-training quantization (M3) with the APIs PyTorch currently recommends.

PyTorch 2.15 marks ``torch.ao.quantization`` as deprecated and points to
torchao. This module uses:

* Dynamic INT8 (DistilBERT): ``torchao.quantization.quantize_`` with
  ``Int8DynamicActivationInt8WeightConfig``. Weights are converted to INT8 once,
  ahead of time. Activations are quantized on the fly at every call, with a
  scale computed from that call's actual values, so no calibration data is
  needed. Only ``nn.Linear`` layers are converted; embeddings, LayerNorm and
  softmax stay FP32.

* Static INT8 (ResNet-18): the PT2E flow in ``torchao.quantization.pt2e``
  with ``X86InductorQuantizer``. The model is exported to a graph, observers
  are inserted, calibration images are run through it to record activation
  ranges, and the graph is converted so that every quantized op is surrounded
  by explicit quantize / dequantize nodes. Activation scales are fixed after
  calibration ("static"), which lets the backend fuse quantize into the
  previous op instead of computing ranges at run time.

  A converted PT2E graph run in eager mode only *simulates* INT8 (it
  dequantizes back to FP32 and uses the FP32 kernels). Real INT8 kernels are
  used only after ``torch.compile`` with Inductor's ``freezing`` option, which
  turns the weights into constants so they can be pre-packed into the oneDNN
  INT8 format and the quantize / dequantize nodes can be fused into INT8 conv
  kernels. Both versions are measured in M3.
"""

from __future__ import annotations

import copy
import io
import types

import torch


def model_size_mb(model: torch.nn.Module) -> float:
    """Size of the model's serialized ``state_dict`` in MB (10^6 bytes): the
    bytes you would ship to run it."""
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / 1e6


# ------------------------------------------------------- dynamic (Linear) ---

def dynamic_int8(model: torch.nn.Module) -> torch.nn.Module:
    """Copy of ``model`` with every nn.Linear converted to dynamic INT8
    (INT8 weights, per-token dynamically quantized INT8 activations)."""
    from torchao.quantization import Int8DynamicActivationInt8WeightConfig, quantize_

    q = copy.deepcopy(model).eval()
    quantize_(q, Int8DynamicActivationInt8WeightConfig())
    return q


# ---------------------------------------------------------- static (CNN) ---

def _basic_block_forward(self, x):
    identity = x
    out = self.relu1(self.bn1(self.conv1(x)))
    out = self.bn2(self.conv2(out))
    if self.downsample is not None:
        identity = self.downsample(x)
    return self.relu2(out + identity)


def split_shared_relus(resnet: torch.nn.Module) -> torch.nn.Module:
    """Give each ReLU call in torchvision's BasicBlock its own module.

    torchvision's BasicBlock calls the *same* ``self.relu`` module twice. The
    x86 quantizer groups graph nodes by the module that produced them, sees
    one ReLU "partition" with two outputs, and refuses it ("Input partition
    has more than one output node"). Two separate ReLU modules compute exactly
    the same thing (``tests/test_ptq.py`` checks the outputs are identical).
    """
    from torchvision.models.resnet import BasicBlock

    for mod in resnet.modules():
        if isinstance(mod, BasicBlock):
            mod.relu1 = torch.nn.ReLU()
            mod.relu2 = torch.nn.ReLU()
            del mod.relu
            mod.forward = types.MethodType(_basic_block_forward, mod)
    return resnet


def drop_unused_attributes(gm: torch.fx.GraphModule) -> torch.fx.GraphModule:
    """Remove parameters and buffers that the graph never reads.

    After conversion, the folded and quantized INT8 weights live in new
    attributes, but the original FP32 weights are still attached to the
    module. They are never used; leaving them in would make the "INT8" model
    look bigger than the FP32 one.
    """
    used = {n.target for n in gm.graph.nodes if n.op == "get_attr"}
    for name, _ in list(gm.named_parameters()) + list(gm.named_buffers()):
        if name not in used:
            owner_path, _, attr = name.rpartition(".")
            owner = gm.get_submodule(owner_path) if owner_path else gm
            delattr(owner, attr)
    return gm


def static_int8_resnet(model: torch.nn.Module, calib_images: torch.Tensor,
                       calib_batch: int = 25) -> torch.fx.GraphModule:
    """Static INT8 ResNet-18 via PT2E + X86InductorQuantizer.

    Activations: uint8, per-tensor affine, ranges from a histogram observer
    over ``calib_images``. Weights: int8, per-output-channel symmetric. Batch
    norm is folded into the preceding convolution before quantization.
    """
    from torchao.quantization.pt2e import allow_exported_model_train_eval
    from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e
    from torchao.quantization.pt2e.quantizer import x86_inductor_quantizer as xiq

    m = split_shared_relus(copy.deepcopy(model).eval())
    example = calib_images[:2]
    batch = torch.export.Dim("batch", min=1, max=1024)
    exported = torch.export.export(m, (example,), dynamic_shapes={"x": {0: batch}}).module()

    quantizer = xiq.X86InductorQuantizer()
    quantizer.set_global(xiq.get_default_x86_inductor_quantization_config())
    prepared = prepare_pt2e(exported, quantizer)
    with torch.no_grad():
        for i in range(0, len(calib_images), calib_batch):
            prepared(calib_images[i:i + calib_batch])
    converted = drop_unused_attributes(convert_pt2e(prepared))
    # Exported graphs refuse .eval() by default. Batch norm is already folded and
    # there is no dropout, so eval mode changes nothing; allowing the call lets
    # the same evaluation and benchmark code run on every variant.
    return allow_exported_model_train_eval(converted)


def compile_frozen(model) -> torch.nn.Module:
    """``torch.compile`` with Inductor freezing turned on.

    Freezing treats weights as constants, which is what lets Inductor pre-pack
    them for oneDNN and swap quantize / dequantize patterns for real INT8
    kernels. The flag is global and read when a new input shape is compiled,
    so it is switched on for the rest of the process.
    """
    import torch._inductor.config as inductor_config

    inductor_config.freezing = True
    return torch.compile(model)
