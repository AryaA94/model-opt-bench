"""Collect hardware, OS and library versions.

Usage: ``python -m optbench.envinfo`` prints Markdown;
``python -m optbench.envinfo --write`` writes ``docs/environment.md``.

Benchmark results are only meaningful next to this information, and results
from two different machines must never be compared.
"""

from __future__ import annotations

import argparse
import os
import platform
import re
import subprocess
import sys
from importlib import metadata
from pathlib import Path

from optbench.paths import REPO_ROOT

PACKAGES = ("torch", "torchvision", "torchao", "transformers", "tokenizers",
            "safetensors", "numpy", "pyarrow", "pillow", "matplotlib", "pytest")
ISA_FLAGS = ("avx2", "fma", "avx512f", "avx512_vnni", "avx_vnni", "avx512_bf16",
             "amx_tile", "amx_int8", "amx_bf16")


def _cpuinfo() -> dict[str, str]:
    try:
        text = Path("/proc/cpuinfo").read_text()
    except OSError:
        return {}
    first = text.split("\n\n")[0]
    return {k.strip(): v.strip() for k, _, v in (ln.partition(":") for ln in first.splitlines())}


def _cmd(args: list[str]) -> str:
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "not found"


def _mem_total_gib() -> str:
    try:
        kb = int(re.search(r"MemTotal:\s+(\d+)", Path("/proc/meminfo").read_text()).group(1))
        return f"{kb / 1024**2:.1f} GiB"
    except (OSError, AttributeError):
        return "unknown"


def _os_name() -> str:
    try:
        rel = dict(ln.split("=", 1) for ln in Path("/etc/os-release").read_text().splitlines() if "=" in ln)
        return rel.get("PRETTY_NAME", "").strip('"')
    except OSError:
        return platform.platform()


def collect() -> dict[str, str]:
    import torch

    cpu = _cpuinfo()
    flags = set(cpu.get("flags", "").split())
    lscpu = _cmd(["lscpu"])
    def lscpu_field(name: str) -> str:
        m = re.search(rf"^{re.escape(name)}:\s+(.+)$", lscpu, re.M)
        return m.group(1).strip() if m else "unknown"

    kernel = platform.release()
    if "microsoft" in kernel.lower():
        virt = "WSL2 (Linux VM on Windows)"
    elif "hypervisor" in flags:
        virt = "virtual machine (CPU reports a hypervisor)"
    else:
        virt = "none detected (bare metal)"

    info = {
        "CPU model": cpu.get("model name", platform.processor() or "unknown"),
        "Logical CPUs": str(os.cpu_count()),
        "Cores per socket": lscpu_field("Core(s) per socket"),
        "Threads per core": lscpu_field("Thread(s) per core"),
        "Sockets": lscpu_field("Socket(s)"),
        "L2 / L3 cache": f"{lscpu_field('L2 cache')} / {lscpu_field('L3 cache')}",
        "Relevant ISA extensions": ", ".join(f for f in ISA_FLAGS if f in flags) or "none",
        "RAM": _mem_total_gib(),
        "Virtualization": virt,
        "OS": _os_name(),
        "Kernel": kernel,
        "Python": sys.version.split()[0],
        "C++ compiler": _cmd(["g++", "--version"]).splitlines()[0] if _cmd(["g++", "--version"]) else "not found",
    }
    for pkg in PACKAGES:
        try:
            info[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            info[pkg] = "not installed"
    info["torch default threads"] = str(torch.get_num_threads())
    info["torch quantized engines"] = ", ".join(torch.backends.quantized.supported_engines)
    par = torch.__config__.parallel_info()
    for key, pat in (("BLAS", r"(Intel\(R\) oneAPI Math Kernel Library Version [\d.]+|OpenBLAS[^\n]*)"),
                     ("oneDNN", r"MKL-DNN (v[\d.]+)|oneDNN (v[\d.]+)")):
        m = re.search(pat, par)
        info[key] = next((g for g in m.groups() if g), m.group(0)) if m else "unknown"
    return info


def _notes(info: dict[str, str]) -> str:
    notes = []
    virt = info["Virtualization"]
    if virt.startswith("virtual machine"):
        notes.append("- This is a **virtual machine** (here: a cloud session container), not a laptop "
                     "and not dedicated hardware. Other tenants may share the physical host, which "
                     "adds timing noise; the benchmark harness reports p95 latency partly to expose that.")
    elif virt.startswith("WSL2"):
        notes.append("- This is **WSL2** on Windows: Linux runs in a lightweight VM. Windows background "
                     "work and power settings affect timings; benchmark on AC power.")
    isa = info["Relevant ISA extensions"]
    if "amx_int8" in isa or "vnni" in isa:
        notes.append("- The CPU has INT8 dot-product instructions (" + isa + "). INT8 speedups "
                     "measured here can differ a lot from a CPU without them.")
    else:
        notes.append("- The CPU has no VNNI/AMX INT8 instructions, so INT8 kernels gain less here.")
    return "\n".join(notes)


def to_markdown(info: dict[str, str]) -> str:
    rows = "\n".join(f"| {k} | {v} |" for k, v in info.items())
    return f"""# Environment

Generated by `python -m optbench.envinfo --write`. Every number in this repo
was measured on this machine with these versions. Do not compare these
numbers with numbers from another machine.

| Item | Value |
|---|---|
{rows}

## Notes

{_notes(info)}
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="write docs/environment.md")
    args = ap.parse_args()
    md = to_markdown(collect())
    if args.write:
        out = REPO_ROOT / "docs" / "environment.md"
        out.write_text(md)
        print(f"wrote {out}")
    else:
        print(md)


if __name__ == "__main__":
    main()
