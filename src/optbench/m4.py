"""M4: torch.compile versus eager, FP32.

Usage: ``python -m optbench.m4`` writes
  results/m4_compile.md          speed, compile time, numerical agreement
  results/m4_profile.md          top operators by CPU time, eager vs compiled
  results/m4_fusion.md           fused kernels Inductor generated, per model

What torch.compile does, in three stages:
1. TorchDynamo reads the Python bytecode of ``forward`` and records the
   PyTorch operations into an FX graph (falling back to Python, a "graph
   break", for anything it cannot trace).
2. AOTAutograd lowers the graph to ATen operators and decomposes composite
   ops into simpler ones.
3. Inductor (the default backend) schedules the graph and generates code. On
   CPU, matrix multiplies and convolutions are sent to library kernels
   (oneDNN / MKL); runs of cheap elementwise and reduction operations are
   *fused* into generated C++ loops (named ``cpp_fused_<ops>_<n>``) so the
   intermediate tensors never go to memory.

Variants: eager; compiled (Inductor defaults); compiled with ``freezing``
(weights become constants, which allows constant folding such as folding
batch norm into convolution and pre-packing weights for oneDNN).
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter

import torch

from optbench import accuracy as acc
from optbench import bench
from optbench import workloads as wl
from optbench.paths import RESULTS

FUSED_KERNEL = re.compile(r"\bcpp_fused_[A-Za-z0-9_]+")
# A call site of a library kernel in generated code, e.g. "extern_kernels.addmm("
# or "torch.ops.aten._scaled_dot_product_flash_attention_for_cpu.default(".
# Requiring "(" skips mentions inside strings and comments.
LIBRARY_CALL = re.compile(r"(extern_kernels\.\w+|torch\.ops\.\w+\.\w+(?:\.\w+)?)\(")


def library_calls(code: str) -> dict[str, int]:
    """Count call sites of operations Inductor hands to library kernels."""
    return dict(Counter(LIBRARY_CALL.findall(code)))


def compile_variant(model: torch.nn.Module, freezing: bool) -> torch.nn.Module:
    """torch.compile with Inductor; ``freezing`` is passed per call (not global)."""
    return torch.compile(model, options={"freezing": freezing})


def first_call_seconds(model, inputs) -> float:
    """Wall time of the first call, which includes tracing and code generation."""
    t0 = time.perf_counter()
    with torch.inference_mode():
        model(**inputs) if isinstance(inputs, dict) else model(*inputs)
    return time.perf_counter() - t0


def logits(out) -> torch.Tensor:
    """Hugging Face models return an output object; vision models a tensor."""
    return out.logits if hasattr(out, "logits") else out


def agreement(ref, out) -> dict:
    """Max absolute and max relative (to the largest reference magnitude)
    difference between two logit tensors (or model outputs carrying .logits)."""
    ref, out = logits(ref), logits(out)
    diff = (out.float() - ref.float()).abs()
    return {"max_abs": float(diff.max()), "max_rel": float(diff.max() / ref.abs().max())}


def fused_kernels(code: str) -> list[str]:
    """Names of the fused C++ kernels defined in Inductor's generated code,
    with the trailing index removed (cpp_fused_add_relu_3 -> cpp_fused_add_relu)."""
    names = {m.group(0) for m in FUSED_KERNEL.finditer(code)}
    return sorted({re.sub(r"_\d+$", "", n) for n in names})


def generated_code(model, inputs) -> str:
    """Compile and run once, returning the source code Inductor generated."""
    from torch._inductor.utils import run_and_get_code

    def call():
        with torch.inference_mode():
            return model(**inputs) if isinstance(inputs, dict) else model(*inputs)
    _, codes = run_and_get_code(call)
    return "\n".join(codes)


def profile_table(model, inputs, rows: int = 10) -> str:
    from torch.profiler import ProfilerActivity, profile

    with torch.inference_mode():
        for _ in range(3):  # warm-up so compilation is not profiled
            model(**inputs) if isinstance(inputs, dict) else model(*inputs)
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            for _ in range(5):
                model(**inputs) if isinstance(inputs, dict) else model(*inputs)
    events = sorted(prof.key_averages(), key=lambda e: e.self_cpu_time_total, reverse=True)
    total = sum(e.self_cpu_time_total for e in events)
    lines = ["| Operator | Calls (5 runs) | Self CPU ms (5 runs) | Share of self CPU time |",
             "|---|---:|---:|---:|"]
    for e in events[:rows]:
        lines.append(f"| `{e.key}` | {e.count} | {e.self_cpu_time_total / 1e3:.1f} | "
                     f"{100 * e.self_cpu_time_total / total:.1f} % |")
    return "\n".join(lines) + "\n"


def run(name: str, model, make_inputs, real_inputs, eval_fn, args) -> dict:
    """Benchmark, agreement, profile and fusion report for one workload."""
    variants = {"eager": model,
                "compiled": compile_variant(model, freezing=False),
                "compiled + freezing": compile_variant(model, freezing=True)}
    compile_s = {}
    for vname, m in variants.items():
        compile_s[vname] = sum(first_call_seconds(m, make_inputs(bs)) for bs in args.batch_sizes)

    with torch.inference_mode():
        ref = model(**real_inputs) if isinstance(real_inputs, dict) else model(*real_inputs)
        agree = {}
        for vname, m in variants.items():
            out = m(**real_inputs) if isinstance(real_inputs, dict) else m(*real_inputs)
            agree[vname] = agreement(ref, out)

    preds = {vname: eval_fn(m) for vname, m in variants.items()}
    changed = {vname: int((p != preds["eager"]).sum()) for vname, p in preds.items()}
    total = len(preds["eager"])

    print(f"benchmarking {name} (interleaved) ...", flush=True)
    stats = bench.compare(variants, make_inputs, args.batch_sizes, args.threads,
                          args.warmup, args.iters, args.repeats)

    probe = make_inputs(8)
    profiles = {v: profile_table(variants[v], probe) for v in ("eager", "compiled + freezing")}
    return {"name": name, "stats": stats, "compile_s": compile_s, "agree": agree,
            "changed": changed, "total": total, "profiles": profiles,
            "fusion": fusion_report(model, make_inputs)}


def fusion_report(model, make_inputs) -> dict:
    """Generated code, fused kernels and library calls at batch size 8."""
    probe = make_inputs(8)
    fusion = {}
    for vname, freezing in (("compiled", False), ("compiled + freezing", True)):
        torch._dynamo.reset()
        code = generated_code(compile_variant(model, freezing), probe)
        fusion[vname] = {"kernels": fused_kernels(code), "extern_calls": library_calls(code),
                         "code": code}
    return fusion


def write_fusion(results: list[dict]) -> None:
    fus = ["# M4: what Inductor fused (batch size 8)", "",
           "Kernel names list the operations fused into one generated C++ loop. "
           "Library calls are operations Inductor hands to an existing kernel "
           "(oneDNN / MKL) instead of generating code; counts are call sites in "
           "the generated code for one forward pass.", ""]
    for r in results:
        for v, f in r["fusion"].items():
            fus += [f"## {r['name']}, {v}", "",
                    f"{len(f['kernels'])} distinct fused kernel types:", ""]
            fus += [f"- `{k}`" for k in f["kernels"]]
            fus += ["", "Library calls in the generated code:", ""]
            fus += [f"- `{k}` x {n}" for k, n in sorted(f["extern_calls"].items(), key=lambda kv: -kv[1])]
            fus.append("")
    (RESULTS / "m4_fusion.md").write_text("\n".join(fus))
    (RESULTS / "raw").mkdir(exist_ok=True)
    for r in results:
        for v, f in r["fusion"].items():
            slug = f"{r['name']}_{v}".lower().replace(" ", "_").replace("+", "plus").replace("-", "")
            (RESULTS / "raw" / f"m4_code_{slug}.py").write_text(f["code"])


def write_reports(results: list[dict], args) -> None:
    m = bench.machine_summary()
    footer = (f"Machine: {m['cpu']}, {m['logical_cpus']} logical CPUs; torch {m['torch']}; "
              f"threads={args.threads}; warm-up={args.warmup}, timed iterations={args.iters} x "
              f"{args.repeats} interleaved repeats. Speedup = eager median / variant median; "
              f"\"(noise)\" = inside the run-to-run spread.\n")
    out = ["# M4: torch.compile vs eager (FP32)", ""]
    for r in results:
        bs = args.batch_sizes
        out += [f"## {r['name']}", "",
                "| Variant | First-call time, all batch sizes (s) | Max abs logit diff vs eager | "
                "Max rel diff | Predictions changed vs eager | "
                + " | ".join(f"Median ms (bs {b})" for b in bs) + " | "
                + " | ".join(f"Speedup (bs {b})" for b in bs) + " |",
                "|---|---:|---:|---:|---:|" + "---:|" * (2 * len(bs))]
        base = r["stats"]["eager"]
        for v, st in r["stats"].items():
            sp = [bench.speedup(b, s) for b, s in zip(base, st)]
            out.append(
                f"| {v} | {r['compile_s'][v]:.1f} | {r['agree'][v]['max_abs']:.2e} | "
                f"{r['agree'][v]['max_rel']:.2e} | {r['changed'][v]} / {r['total']} | "
                + " | ".join(f"{s.median_ms:.2f}" for s in st) + " | "
                + " | ".join("baseline" if v == "eager" else f"{x:.2f}x" + ("" if sig else " (noise)")
                             for x, sig in sp) + " |")
        out += ["", "| Variant | Batch | Median ms | p95 ms | Run-to-run spread | Throughput (items/s) |",
                "|---|---:|---:|---:|---:|---:|"]
        for v, st in r["stats"].items():
            for s in st:
                out.append(f"| {v} | {s.batch_size} | {s.median_ms:.2f} | {s.p95_ms:.2f} | "
                           f"{s.spread_pct:.1f} % | {s.throughput:.1f} |")
        out.append("")
    out.append(footer)
    (RESULTS / "m4_compile.md").write_text("\n".join(out))

    prof = ["# M4: top operators by self CPU time (batch size 8, 5 runs after warm-up)", ""]
    for r in results:
        for v, table in r["profiles"].items():
            prof += [f"## {r['name']}, {v}", "", table]
    prof.append(footer)
    (RESULTS / "m4_profile.md").write_text("\n".join(prof))

    write_fusion(results)
    (RESULTS / "raw" / "m4_compile.json").write_text(json.dumps(
        [{k: (v if k not in ("stats", "fusion", "profiles") else None) for k, v in r.items()}
         | {"stats": {v: [s.__dict__ for s in st] for v, st in r["stats"].items()}}
         for r in results], indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description="torch.compile vs eager")
    ap.add_argument("--batch-sizes", nargs="+", type=int, default=list(bench.DEFAULT_BATCH_SIZES))
    ap.add_argument("--threads", type=int, default=bench.DEFAULT_THREADS)
    ap.add_argument("--warmup", type=int, default=bench.DEFAULT_WARMUP)
    ap.add_argument("--iters", type=int, default=bench.DEFAULT_ITERS)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--fusion-only", action="store_true",
                    help="only regenerate results/m4_fusion.md (about 2 minutes)")
    args = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(args.threads)
    if args.fusion_only:
        distil, _ = wl.load_distilbert()
        write_fusion([{"name": "ResNet-18", "fusion": fusion_report(wl.load_resnet18(), bench.vision_inputs)},
                      {"name": "DistilBERT", "fusion": fusion_report(distil, bench.text_inputs)}])
        print((RESULTS / "m4_fusion.md").read_text())
        return

    _, eval_rec = wl.imagenette_split(wl.imagenette_records())
    x_eval = acc.preprocess_images(eval_rec)
    resnet = wl.load_resnet18()
    r1 = run("ResNet-18", resnet, bench.vision_inputs, (x_eval[:64],),
             lambda m: acc.vision_predictions(m, x_eval), args)
    del x_eval

    distil, tok = wl.load_distilbert()
    sentences, _ = wl.load_sst2()
    real = dict(tok(sentences[:64], padding=True, return_tensors="pt"))
    r2 = run("DistilBERT", distil, bench.text_inputs, real,
             lambda m: acc.text_predictions(m, tok, sentences), args)

    write_reports([r1, r2], args)
    print((RESULTS / "m4_compile.md").read_text())
    print("wrote results/m4_compile.md, m4_profile.md, m4_fusion.md")


if __name__ == "__main__":
    main()
