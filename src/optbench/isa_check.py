"""Which CPU instruction set do the oneDNN kernels actually use? (M3)

Usage: ``python -m optbench.isa_check`` writes ``results/m3_isa.md``.

Runs compiled (freezing) FP32 and static-INT8 ResNet-18 once each with
``ONEDNN_VERBOSE=1``, which makes oneDNN print one line per executed kernel,
including the implementation name such as ``brg_conv_fwd:avx512_core``. The
suffix is the instruction set: ``avx512_core`` is AVX-512 vector code,
``..._amx`` uses the AMX matrix units. Random weights are enough: the kernel
choice depends on data types and shapes, not on weight values.
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections import Counter

from optbench.paths import RESULTS

_CHILD = r"""
import torch, warnings
warnings.filterwarnings("ignore")
from torchvision.models import resnet18
from optbench import ptq
torch.set_num_threads(4); torch.manual_seed(0)
x = torch.randn(8, 3, 224, 224)
q = ptq.compile_frozen(ptq.static_int8_resnet(resnet18(weights=None).eval(), x))
f = torch.compile(resnet18(weights=None).eval(), options={"freezing": True})
with torch.inference_mode():
    q(x); f(x)
    print("MARKER int8 static, compiled", flush=True); q(x)
    print("MARKER fp32 compiled", flush=True); f(x)
    print("MARKER end", flush=True)
"""


def parse(log: str) -> dict[str, Counter]:
    """Count (primitive, implementation) pairs of executed conv/matmul kernels per section."""
    out: dict[str, Counter] = {}
    section = None
    for line in log.splitlines():
        if line.startswith("MARKER "):
            section = line[len("MARKER "):].strip()
            if section != "end":
                out[section] = Counter()
            continue
        parts = line.split(",")
        if section in out and len(parts) > 6 and parts[0] == "onednn_verbose" \
                and parts[3] == "exec" and parts[5] in ("convolution", "matmul"):
            out[section][(parts[5], parts[6])] += 1
    return out


def main() -> None:
    env = dict(os.environ, ONEDNN_VERBOSE="1")
    log = subprocess.run([sys.executable, "-c", _CHILD], env=env, capture_output=True,
                         text=True, check=True).stdout
    counts = parse(log)
    lines = ["| Model | oneDNN primitive | Implementation (kernel:ISA) | Calls in one forward pass |",
             "|---|---|---|---:|"]
    for section, c in counts.items():
        for (prim, impl), n in sorted(c.items()):
            lines.append(f"| {section} | {prim} | `{impl}` | {n} |")
    md = "\n".join(lines) + "\n\nBatch size 8; logged with `ONEDNN_VERBOSE=1`.\n"
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "m3_isa.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
