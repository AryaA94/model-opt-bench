"""Correctness of the M6 Triton kernel, run on CPU with Triton's interpreter.

This checks the kernel's logic (indexing, masking, reductions) only. It says
nothing about GPU performance. Skipped if Triton is not installed.
"""

import json
import os
from pathlib import Path

import pytest
import torch

os.environ.setdefault("TRITON_INTERPRET", "1")  # must be set before triton is imported
triton = pytest.importorskip("triton")

from optbench import fused  # noqa: E402
from optbench.paths import REPO_ROOT  # noqa: E402

TOL = dict(atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("shape", [(1, 768), (16, 768), (2, 4, 768), (5, 37), (3, 1)])
def test_triton_kernel_matches_unfused(shape):
    from optbench.triton_add_layernorm import triton_add_layernorm

    g = torch.Generator().manual_seed(0)
    x, r = torch.randn(*shape, generator=g), torch.randn(*shape, generator=g)
    w, b = 1 + 0.1 * torch.randn(shape[-1], generator=g), 0.1 * torch.randn(shape[-1], generator=g)
    assert torch.allclose(triton_add_layernorm(x, r, w, b), fused.unfused_add_layernorm(x, r, w, b), **TOL)


def test_notebook_kernel_is_identical_to_module():
    nb = json.loads((REPO_ROOT / "notebooks" / "m6_triton_colab.ipynb").read_text())
    module = (REPO_ROOT / "src" / "optbench" / "triton_add_layernorm.py").read_text()
    sources = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert module.strip("\n") in sources
