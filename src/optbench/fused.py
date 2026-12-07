"""M5: a fused residual-add + LayerNorm C++ operator.

``load()`` compiles ``csrc/fused_add_layernorm.cpp`` the first time it is
called (about a minute) with ``torch.utils.cpp_extension.load`` and caches the
build under ``artifacts/build``. Flags: ``-O3`` for optimisation,
``-march=native`` to use this CPU's vector instructions, and ``-fopenmp``
(compile and link). OpenMP does two jobs here: ``at::parallel_for`` is built
on ``#pragma omp parallel``, so without it the kernel silently runs on one
thread (the bug in the first version), and ``#pragma omp simd`` lets the
compiler vectorise the two reductions without allowing any other
floating-point reordering (no ``-ffast-math``).
"""

from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path

import torch

from optbench.paths import ARTIFACTS, REPO_ROOT

SOURCE = REPO_ROOT / "src" / "optbench" / "csrc" / "fused_add_layernorm.cpp"


@lru_cache(maxsize=1)
def load():
    from torch.utils.cpp_extension import load as _load

    # torch looks for the ``ninja`` executable on PATH. pip installs it next
    # to the interpreter (``.venv/bin``), which is not on PATH when the venv
    # is used without being activated (``.venv/bin/python``, as the Makefile
    # does), so put the interpreter's directory first.
    bindir = str(Path(sys.executable).parent)
    if bindir not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = bindir + os.pathsep + os.environ.get("PATH", "")

    build = ARTIFACTS / "build" / "fused_add_layernorm"
    build.mkdir(parents=True, exist_ok=True)
    return _load(name="optbench_fused_add_layernorm", sources=[str(SOURCE)],
                 extra_cflags=["-O3", "-march=native", "-fopenmp"],
                 extra_ldflags=["-fopenmp"],
                 build_directory=str(build), verbose=False)


def fused_add_layernorm(x, residual, weight, bias, eps: float = 1e-12) -> torch.Tensor:
    return load().fused_add_layernorm(x, residual, weight, bias, eps)


def unfused_add_layernorm(x, residual, weight, bias, eps: float = 1e-12) -> torch.Tensor:
    """The reference: two separate PyTorch operators."""
    return torch.nn.functional.layer_norm(x + residual, (x.shape[-1],), weight, bias, eps)


class Fused(torch.nn.Module):
    def __init__(self, weight, bias, eps=1e-12):
        super().__init__()
        self.weight, self.bias, self.eps = weight, bias, eps

    def forward(self, x, residual):
        return fused_add_layernorm(x, residual, self.weight, self.bias, self.eps)


class Unfused(Fused):
    def forward(self, x, residual):
        return unfused_add_layernorm(x, residual, self.weight, self.bias, self.eps)
