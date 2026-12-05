"""M3: post-training quantization results.

Usage: ``python -m optbench.m3`` writes ``results/m3_quantization.md`` (about
15 minutes on the 4-vCPU machine in docs/environment.md).

ResNet-18 variants
    fp32 eager               the M1/M2 baseline
    fp32 compiled            torch.compile + freezing, FP32 weights
    int8 static, eager       PT2E-converted graph run as-is: INT8 is only
                             simulated (quantize -> dequantize -> FP32 kernels)
    int8 static, compiled    same graph after torch.compile + freezing: real
                             INT8 oneDNN kernels
The fp32 compiled row is there so that the INT8 gain is not confused with the
gain from compiling: compare "int8 static, compiled" with "fp32 compiled".

DistilBERT variants
    fp32 eager
    int8 dynamic, eager      torchao Int8DynamicActivationInt8Weight on all nn.Linear

All variants of one model are benchmarked interleaved in one process
(``bench.compare``). Accuracy uses the same fixed evaluation sets as M2, and
"predictions changed" counts evaluation examples whose predicted class differs
from FP32 eager.
"""

from __future__ import annotations

import argparse
import json
import time

import torch

from optbench import accuracy as acc
from optbench import bench, ptq
from optbench import workloads as wl
from optbench.paths import RESULTS


def _row(name, size, base_size, accuracy: acc.Accuracy, base_acc: acc.Accuracy,
         changed: int, stats: list[bench.Stats], base_stats: list[bench.Stats], prep_s: float):
    return {
        "variant": name, "size_mb": size, "size_vs_fp32": size / base_size,
        "accuracy": accuracy.value, "correct": accuracy.correct, "total": accuracy.total,
        "delta_points": 100 * (accuracy.value - base_acc.value), "changed": changed,
        "prep_s": prep_s,
        "stats": [s.__dict__ | {"spread_pct": s.spread_pct, "p95_over_median": s.p95_over_median}
                  for s in stats],
        "speedups": [bench.speedup(b, s) for b, s in zip(base_stats, stats)],
    }


def summary_table(title: str, rows: list[dict], batch_sizes) -> str:
    bs_cols = " | ".join(f"Median ms (bs {b})" for b in batch_sizes)
    sp_cols = " | ".join(f"Speedup (bs {b})" for b in batch_sizes)
    lines = [f"#### {title}", "",
             f"| Variant | Size MB | Size vs FP32 | Accuracy | Change (points) | Predictions changed | "
             f"{bs_cols} | Throughput bs {batch_sizes[-1]} (items/s) | {sp_cols} |",
             "|---|---:|---:|---:|---:|---:|" + "---:|" * (2 * len(batch_sizes) + 1)]
    for r in rows:
        meds = " | ".join(f"{s['median_ms']:.2f}" for s in r["stats"])
        if r["variant"] == rows[0]["variant"]:
            sps = " | ".join("baseline" for _ in r["speedups"])
        else:
            sps = " | ".join(f"{x:.2f}x" + ("" if sig else " (noise)") for x, sig in r["speedups"])
        lines.append(
            f"| {r['variant']} | {r['size_mb']:.1f} | {100 * r['size_vs_fp32']:.0f} % | "
            f"{100 * r['accuracy']:.2f} % | {r['delta_points']:+.2f} | {r['changed']} / {r['total']} | "
            f"{meds} | {r['stats'][-1]['throughput']:.1f} | {sps} |")
    return "\n".join(lines) + "\n"


def _stats(d: dict) -> bench.Stats:
    keep = {k: v for k, v in d.items() if k in bench.Stats.__dataclass_fields__}
    return bench.Stats(**keep)


def int8_vs_compiled_table(rows: list[dict], batch_sizes) -> str:
    """The fair INT8 comparison: INT8 compiled vs FP32 compiled, so the gain from
    compiling is not counted as a gain from quantizing."""
    by = {r["variant"]: r for r in rows}
    base, q = by["fp32 compiled"], by["int8 static, compiled"]
    cells = []
    for b, s in zip(base["stats"], q["stats"]):
        ratio, sig = bench.speedup(_stats(b), _stats(s))
        cells.append(f"{ratio:.2f}x" + ("" if sig else " (noise)"))
    return ("| ResNet-18 comparison | " + " | ".join(f"Speedup (bs {b})" for b in batch_sizes) + " |\n"
            "|---|" + "---:|" * len(batch_sizes) + "\n"
            "| int8 static, compiled vs fp32 compiled | " + " | ".join(cells) + " |\n")


def latency_table(rows: list[dict]) -> str:
    lines = ["| Variant | Batch | Median ms | p95 ms | p95/median | Run-to-run spread | Throughput (items/s) |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        for s in r["stats"]:
            lines.append(f"| {r['variant']} | {s['batch_size']} | {s['median_ms']:.2f} | {s['p95_ms']:.2f} | "
                         f"{s['p95_over_median']:.2f} | {s['spread_pct']:.1f} % | {s['throughput']:.1f} |")
    return "\n".join(lines) + "\n"


def run_resnet(args) -> list[dict]:
    records = wl.imagenette_records()
    calib_rec, eval_rec = wl.imagenette_split(records)
    print(f"preprocessing {len(eval_rec)} eval + {len(calib_rec)} calibration images ...", flush=True)
    x_eval = acc.preprocess_images(eval_rec)
    x_calib = acc.preprocess_images(calib_rec)

    fp32 = wl.load_resnet18()
    t0 = time.perf_counter()
    int8 = ptq.static_int8_resnet(fp32, x_calib)
    quant_s = time.perf_counter() - t0
    variants = {
        "fp32 eager": (fp32, 0.0),
        "fp32 compiled": (ptq.compile_frozen(wl.load_resnet18()), 0.0),
        "int8 static, eager (simulated INT8)": (int8, quant_s),
        "int8 static, compiled": (ptq.compile_frozen(int8), quant_s),
    }
    sizes = {"fp32 eager": ptq.model_size_mb(fp32), "fp32 compiled": ptq.model_size_mb(fp32),
             "int8 static, eager (simulated INT8)": ptq.model_size_mb(int8),
             "int8 static, compiled": ptq.model_size_mb(int8)}

    preds, accs = {}, {}
    for name, (model, _) in variants.items():
        t0 = time.perf_counter()
        preds[name] = acc.vision_predictions(model, x_eval)
        accs[name] = acc.vision_accuracies(preds[name], eval_rec)[0]
        print(f"  accuracy {name}: {100 * accs[name].value:.2f} % ({time.perf_counter() - t0:.0f} s)", flush=True)
    del x_eval

    print("benchmarking ResNet-18 variants (interleaved) ...", flush=True)
    stats = bench.compare({n: m for n, (m, _) in variants.items()}, bench.vision_inputs,
                          args.batch_sizes, args.threads, args.warmup, args.iters, args.repeats)
    base = "fp32 eager"
    return [_row(n, sizes[n], sizes[base], accs[n], accs[base],
                 int((preds[n] != preds[base]).sum()), stats[n], stats[base], prep)
            for n, (_, prep) in variants.items()]


def run_distilbert(args) -> list[dict]:
    fp32, tok = wl.load_distilbert()
    t0 = time.perf_counter()
    int8 = ptq.dynamic_int8(fp32)
    quant_s = time.perf_counter() - t0
    variants = {"fp32 eager": (fp32, 0.0), "int8 dynamic, eager": (int8, quant_s)}
    sentences, labels = wl.load_sst2()
    preds, accs, sizes = {}, {}, {}
    for name, (model, _) in variants.items():
        preds[name] = acc.text_predictions(model, tok, sentences)
        accs[name] = acc.text_accuracy(preds[name], labels)
        sizes[name] = ptq.model_size_mb(model)
        print(f"  accuracy {name}: {100 * accs[name].value:.2f} %", flush=True)
    print("benchmarking DistilBERT variants (interleaved) ...", flush=True)
    stats = bench.compare({n: m for n, (m, _) in variants.items()}, bench.text_inputs,
                          args.batch_sizes, args.threads, args.warmup, args.iters, args.repeats)
    base = "fp32 eager"
    return [_row(n, sizes[n], sizes[base], accs[n], accs[base],
                 int((preds[n] != preds[base]).sum()), stats[n], stats[base], prep)
            for n, (_, prep) in variants.items()]


def render(data: dict) -> str:
    m, a = data["machine"], data["args"]
    resnet, distil, bs = data["resnet18"], data["distilbert"], a["batch_sizes"]
    footer = (f"Machine: {m['cpu']}, {m['logical_cpus']} logical CPUs; torch {m['torch']}; "
              f"threads={a['threads']}; warm-up={a['warmup']}, timed iterations={a['iters']} x "
              f"{a['repeats']} interleaved repeats per variant and batch size. Speedup = FP32 eager "
              f"median / variant median; \"(noise)\" means the ratio is inside the run-to-run "
              f"spread of one of the two rows. Accuracy: ResNet-18 top-1 on the 3,825 Imagenette "
              f"eval images, DistilBERT on the 872 SST-2 validation sentences. Size: serialized "
              f"state_dict.\n")
    return "\n".join([
        summary_table("ResNet-18, static INT8 (PT2E, X86InductorQuantizer, 100 calibration images)",
                      resnet, bs),
        int8_vs_compiled_table(resnet, bs),
        summary_table("DistilBERT, dynamic INT8 on nn.Linear (torchao)", distil, bs),
        footer,
        "##### Latency detail", "",
        latency_table(resnet + [r | {"variant": "DistilBERT " + r["variant"]} for r in distil]),
    ])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--batch-sizes", nargs="+", type=int, default=list(bench.DEFAULT_BATCH_SIZES))
    ap.add_argument("--threads", type=int, default=bench.DEFAULT_THREADS)
    ap.add_argument("--warmup", type=int, default=bench.DEFAULT_WARMUP)
    ap.add_argument("--iters", type=int, default=bench.DEFAULT_ITERS)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--render-only", action="store_true",
                    help="rebuild the tables from results/raw/m3_quantization.json without measuring")
    args = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(args.threads)

    raw = RESULTS / "raw" / "m3_quantization.json"
    if args.render_only:
        data = json.loads(raw.read_text())
    else:
        data = {"resnet18": run_resnet(args), "distilbert": run_distilbert(args),
                "machine": bench.machine_summary(), "args": vars(args)}
        (RESULTS / "raw").mkdir(parents=True, exist_ok=True)
        raw.write_text(json.dumps(data, indent=2))
    md = render(data)
    (RESULTS / "m3_quantization.md").write_text(md)
    print(md)
    print("wrote results/m3_quantization.md")


if __name__ == "__main__":
    main()
