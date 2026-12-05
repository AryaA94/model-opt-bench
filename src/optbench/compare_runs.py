"""Compare two full runs of ``make bench`` (M7 reproducibility check).

Usage: ``python -m optbench.compare_runs OLD_RESULTS_DIR NEW_RESULTS_DIR``
writes ``results/m7_reproducibility.md``.

Accuracy and prediction counts are deterministic and must match exactly.
Latencies are not: the table shows, per experiment, how far each median in the
new run moved from the old one (new / old). Comparing two runs of the same code
on the same machine is the honest way to show how much any single number in
this repo can be trusted.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from optbench.paths import RESULTS


def _medians(raw: Path) -> dict[str, dict[tuple, float]]:
    """{experiment: {(variant, batch/rows): median_ms}} from the raw JSON files."""
    out: dict[str, dict[tuple, float]] = {}
    f = raw / "m1_fp32_baseline.json"
    if f.exists():
        out["M1 FP32 baseline"] = {(r["workload"], s["batch_size"]): s["median_ms"]
                                   for r in json.loads(f.read_text()) for s in r["stats"]}
    f = raw / "m3_quantization.json"
    if f.exists():
        d = json.loads(f.read_text())
        out["M3 quantization"] = {(w, r["variant"], s["batch_size"]): s["median_ms"]
                                  for w in ("resnet18", "distilbert") for r in d[w] for s in r["stats"]}
    f = raw / "m4_compile.json"
    if f.exists():
        out["M4 torch.compile"] = {(r["name"], v, s["batch_size"]): s["median_ms"]
                                   for r in json.loads(f.read_text())
                                   for v, st in r["stats"].items() for s in st}
    f = raw / "m5_fused.json"
    if f.exists():
        out["M5 fused operator"] = {(v, s["batch_size"]): s["median_ms"]
                                    for v, st in json.loads(f.read_text())["stats"].items() for s in st}
    return out


def _accuracies(raw: Path, results: Path) -> dict[str, object]:
    acc: dict[str, object] = {}
    if (results / "m2_accuracy.md").exists():
        acc["M2 accuracy table"] = (results / "m2_accuracy.md").read_text()
    f = raw / "m3_quantization.json"
    if f.exists():
        d = json.loads(f.read_text())
        acc["M3 accuracies and changed predictions"] = [
            (r["variant"], r["correct"], r["changed"]) for w in ("resnet18", "distilbert") for r in d[w]]
    f = raw / "m4_compile.json"
    if f.exists():
        acc["M4 changed predictions"] = [(r["name"], r["changed"]) for r in json.loads(f.read_text())]
    return acc


def _headlines(raw: Path) -> dict[str, list[float]]:
    """Key speedups (ratio of medians) per batch size / size, from raw JSON.
    A headline whose variants are missing from a run is skipped."""
    h: dict[str, list[float]] = {}
    for part in (_m3_headlines, _m4_headlines, _m5_headlines):
        try:
            h.update(part(raw))
        except (KeyError, StopIteration):
            pass
    return h


def _m3_headlines(raw: Path) -> dict[str, list[float]]:
    h: dict[str, list[float]] = {}
    f = raw / "m3_quantization.json"
    if f.exists():
        d = json.loads(f.read_text())
        rv = {r["variant"]: [s["median_ms"] for s in r["stats"]] for r in d["resnet18"]}
        dv = {r["variant"]: [s["median_ms"] for s in r["stats"]] for r in d["distilbert"]}
        h["ResNet-18 INT8 compiled vs FP32 compiled (bs 1, 8, 32)"] = [
            a / b for a, b in zip(rv["fp32 compiled"], rv["int8 static, compiled"])]
        h["DistilBERT dynamic INT8 vs FP32 eager (bs 1, 8, 32)"] = [
            a / b for a, b in zip(dv["fp32 eager"], dv["int8 dynamic, eager"])]
    return h


def _m4_headlines(raw: Path) -> dict[str, list[float]]:
    h: dict[str, list[float]] = {}
    f = raw / "m4_compile.json"
    if f.exists():
        for r in json.loads(f.read_text()):
            st = {v: [s["median_ms"] for s in x] for v, x in r["stats"].items()}
            h[f"{r['name']} compiled + freezing vs eager (bs 1, 8, 32)"] = [
                a / b for a, b in zip(st["eager"], st["compiled + freezing"])]
    return h


def _m5_headlines(raw: Path) -> dict[str, list[float]]:
    h: dict[str, list[float]] = {}
    f = raw / "m5_fused.json"
    if f.exists():
        st = {v: [s["median_ms"] for s in x] for v, x in json.loads(f.read_text())["stats"].items()}
        u = next(k for k in st if k.startswith("unfused"))
        fu = next(k for k in st if k.startswith("fused"))
        h["Fused add+LayerNorm vs unfused (128 ... 131,072 rows)"] = [a / b for a, b in zip(st[u], st[fu])]
    return h


def compare(old: Path, new: Path) -> str:
    mo, mn = _medians(old / "raw"), _medians(new / "raw")
    lines = ["| Experiment | Medians compared | New / old: median | Smallest | Largest | "
             "Within +/- 10 % | Within +/- 25 % |", "|---|---:|---:|---:|---:|---:|---:|"]
    for exp in mo:
        keys = sorted(set(mo[exp]) & set(mn.get(exp, {})), key=str)
        if not keys:
            continue
        r = np.array([mn[exp][k] / mo[exp][k] for k in keys])
        lines.append(f"| {exp} | {len(r)} | {np.median(r):.2f} | {r.min():.2f} | {r.max():.2f} | "
                     f"{np.mean(np.abs(r - 1) <= 0.10) * 100:.0f} % | {np.mean(np.abs(r - 1) <= 0.25) * 100:.0f} % |")
    ho, hn = _headlines(old / "raw"), _headlines(new / "raw")
    lines += ["", "| Headline speedup | Old run | New run |", "|---|---|---|"]
    for k in ho:
        if k in hn:
            lines.append(f"| {k} | {', '.join(f'{x:.2f}x' for x in ho[k])} | "
                         f"{', '.join(f'{x:.2f}x' for x in hn[k])} |")
    ao, an = _accuracies(old / "raw", old), _accuracies(new / "raw", new)
    lines += ["", "| Deterministic result | Identical in both runs |", "|---|---|"]
    for k in ao:
        if k in an:
            lines.append(f"| {k} | {'yes' if ao[k] == an[k] else 'NO'} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    old, new = Path(sys.argv[1]), Path(sys.argv[2])
    md = compare(old, new)
    (RESULTS / "m7_reproducibility.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
