"""M5: fused add + LayerNorm (C++) vs unfused PyTorch vs torch.compile.

Usage: ``python -m optbench.m5`` writes ``results/m5_fused.md``.

Shapes are (rows, 768), 768 being DistilBERT's hidden size; rows = batch x
sequence length (e.g. 8 x 128 = 1024). The sizes go from a working set that
fits in this CPU's caches to one far larger than its 260 MiB L3 cache, where
every byte has to come from main memory.

Effective bandwidth = minimum bytes the operation must move / median time,
with minimum bytes = 3 x rows x 768 x 4 (read x, read residual, write y).
It is compared with the bandwidth of a plain tensor copy of the same output
size on this machine (``copy_``: read N + write N), measured the same way. That
copy is a practical ceiling for a memory-bound operation here; it is not the
hardware's datasheet peak, which a VM does not publish.
"""

from __future__ import annotations

import argparse
import json

import torch

from optbench import bench, fused
from optbench.paths import RESULTS

HIDDEN = 768
DEFAULT_ROWS = (128, 1024, 8192, 65536, 131072)


def make_inputs(rows: int, hidden: int = HIDDEN) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(rows)
    return torch.randn(rows, hidden, generator=g), torch.randn(rows, hidden, generator=g)


def params(hidden: int = HIDDEN):
    g = torch.Generator().manual_seed(1)
    return 1 + 0.1 * torch.randn(hidden, generator=g), 0.1 * torch.randn(hidden, generator=g)


def numerics(rows: int = 1024) -> dict:
    """Max abs error of fused and unfused float32 results against a float64 reference."""
    x, r = make_inputs(rows)
    w, b = params()
    ref = torch.nn.functional.layer_norm((x.double() + r.double()), (HIDDEN,), w.double(), b.double(), 1e-12)
    f = fused.fused_add_layernorm(x, r, w, b)
    u = fused.unfused_add_layernorm(x, r, w, b)
    return {"fused_vs_unfused": float((f - u).abs().max()),
            "fused_vs_fp64": float((f.double() - ref).abs().max()),
            "unfused_vs_fp64": float((u.double() - ref).abs().max())}


class Copy(torch.nn.Module):
    def forward(self, x, residual):
        return x.clone()  # read N, write N


def main() -> None:
    ap = argparse.ArgumentParser(description="fused add+LayerNorm benchmark")
    ap.add_argument("--rows", nargs="+", type=int, default=list(DEFAULT_ROWS))
    ap.add_argument("--threads", type=int, default=bench.DEFAULT_THREADS)
    ap.add_argument("--warmup", type=int, default=bench.DEFAULT_WARMUP)
    ap.add_argument("--iters", type=int, default=bench.DEFAULT_ITERS)
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    fused.load()  # build before timing

    w, b = params()
    unfused = fused.Unfused(w, b)
    variants = {"unfused eager (add, then layer_norm)": unfused,
                "fused C++ extension": fused.Fused(w, b),
                "torch.compile of unfused": torch.compile(fused.Unfused(w, b)),
                "copy (bandwidth reference)": Copy()}
    num = numerics()
    stats = bench.compare(variants, make_inputs, args.rows, args.threads, args.warmup,
                          args.iters, args.repeats)

    names = list(variants)
    u_name, f_name, c_name, copy_name = names
    lines = ["| Rows x 768 | MB per tensor | Unfused ms | Fused C++ ms | torch.compile ms | "
             "Fused vs unfused | torch.compile vs unfused | Fused vs torch.compile | "
             "Fused GB/s | Copy GB/s | Fused as % of copy |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for i, rows in enumerate(args.rows):
        su, sf, sc, sk = (stats[n][i] for n in names)
        n_bytes = rows * HIDDEN * 4
        fused_gbs = 3 * n_bytes / (sf.median_ms / 1e3) / 1e9
        copy_gbs = 2 * n_bytes / (sk.median_ms / 1e3) / 1e9

        def sp(a, b_):
            r, sig = bench.speedup(a, b_)
            return f"{r:.2f}x" + ("" if sig else " (noise)")
        lines.append(f"| {rows} | {n_bytes / 1e6:.1f} | {su.median_ms:.3f} | {sf.median_ms:.3f} | "
                     f"{sc.median_ms:.3f} | {sp(su, sf)} | {sp(su, sc)} | {sp(sc, sf)} | "
                     f"{fused_gbs:.1f} | {copy_gbs:.1f} | {100 * fused_gbs / copy_gbs:.0f} % |")
    detail = ["| Variant | Rows | Median ms | p95 ms | Run-to-run spread |", "|---|---:|---:|---:|---:|"]
    for n in names:
        for s in stats[n]:
            detail.append(f"| {n} | {s.batch_size} | {s.median_ms:.3f} | {s.p95_ms:.3f} | {s.spread_pct:.1f} % |")
    m = bench.machine_summary()
    md = "\n".join([
        "#### Numerical check (1024 x 768, float32)", "",
        "| Comparison | Max abs difference |", "|---|---:|",
        f"| fused vs unfused PyTorch | {num['fused_vs_unfused']:.2e} |",
        f"| fused vs float64 reference | {num['fused_vs_fp64']:.2e} |",
        f"| unfused PyTorch vs float64 reference | {num['unfused_vs_fp64']:.2e} |", "",
        "#### Speed", "", *lines, "",
        f"Machine: {m['cpu']}, {m['logical_cpus']} logical CPUs; torch {m['torch']}; threads={args.threads}; "
        f"warm-up={args.warmup}, timed iterations={args.iters} x {args.repeats} interleaved repeats. "
        "Speedup = ratio of medians; \"(noise)\" = inside the run-to-run spread. GB/s uses the minimum "
        "traffic: 3 tensors for add+LayerNorm, 2 for copy.", "",
        "##### Latency detail", "", *detail, ""])
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "m5_fused.md").write_text(md)
    (RESULTS / "raw").mkdir(exist_ok=True)
    (RESULTS / "raw" / "m5_fused.json").write_text(json.dumps(
        {"numerics": num, "args": vars(args), "machine": m,
         "stats": {n: [s.__dict__ for s in st] for n, st in stats.items()}}, indent=2))
    print(md)


if __name__ == "__main__":
    main()
