"""Latency and throughput harness.

Methodology (each step and the reason for it):

1. Fixed thread count (``torch.set_num_threads``). PyTorch's CPU speed depends
   heavily on how many threads its kernels use; leaving it at the default
   makes results depend on whatever the machine decides that day.
2. ``model.eval()`` and ``torch.inference_mode()``. ``eval`` switches off
   dropout and makes batch norm use its stored statistics; ``inference_mode``
   stops autograd from recording the graph and keeping tensors alive for a
   backward pass that never happens. Both change the work done, so both must
   be on for an inference benchmark.
3. Warm-up runs, not timed. The first calls pay one-off costs: memory
   allocation, oneDNN picking and caching kernels for these shapes, lazy
   initialisation, cold CPU caches. Timing them would measure set-up, not
   steady-state inference.
4. Many timed repetitions, each timed on its own with ``perf_counter_ns``
   (a monotonic, high-resolution clock), with the Python garbage collector
   paused so a collection cannot land inside one run.
5. Median and p95, not the mean. Latency distributions have a long right tail
   (other processes, interrupts, a noisy neighbour on a VM). The median is the
   typical run and ignores rare outliers; p95 shows how bad the tail is. The
   mean is reported too, but one slow outlier can drag it far from typical.
6. Throughput = batch size / median latency, in items per second. Larger
   batches usually raise throughput but also raise latency per call; both
   numbers are reported for batch sizes 1, 8 and 32.

Percentiles use ``numpy.percentile`` with its default linear interpolation.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import time
from dataclasses import asdict, dataclass, field
from typing import Callable

import numpy as np
import torch

from optbench.paths import RESULTS

DEFAULT_BATCH_SIZES = (1, 8, 32)
DEFAULT_THREADS = 4
DEFAULT_WARMUP = 10
DEFAULT_ITERS = 50
TEXT_SEQ_LEN = 128


@dataclass
class Stats:
    batch_size: int
    iters: int
    median_ms: float
    p95_ms: float
    mean_ms: float
    min_ms: float
    max_ms: float
    throughput: float  # items per second, from the median
    repeat_medians_ms: list[float] = field(default_factory=list)

    @property
    def p95_over_median(self) -> float:
        return self.p95_ms / self.median_ms

    @property
    def spread_pct(self) -> float:
        """Run-to-run spread: (slowest - fastest) / fastest repeat median, in %.
        0 when there is only one repeat."""
        m = self.repeat_medians_ms
        return 100.0 * (max(m) - min(m)) / min(m) if len(m) > 1 else 0.0


def summarize(times_s: list[float], batch_size: int,
              repeats: list[list[float]] | None = None) -> Stats:
    """Turn per-iteration wall times (seconds) into summary statistics.

    ``repeats`` optionally gives the same timings split by repeat, to record
    each repeat's median (for the run-to-run spread)."""
    if not times_s:
        raise ValueError("no timings")
    t = np.asarray(times_s, dtype=np.float64)
    median = float(np.median(t))
    return Stats(
        batch_size=batch_size,
        iters=len(t),
        median_ms=median * 1e3,
        p95_ms=float(np.percentile(t, 95)) * 1e3,
        mean_ms=float(t.mean()) * 1e3,
        min_ms=float(t.min()) * 1e3,
        max_ms=float(t.max()) * 1e3,
        throughput=batch_size / median,
        repeat_medians_ms=[float(np.median(r)) * 1e3 for r in (repeats or [])],
    )


def time_fn(fn: Callable[[], object], warmup: int, iters: int,
            clock: Callable[[], int] = time.perf_counter_ns) -> list[float]:
    """Call ``fn`` ``warmup`` times untimed, then ``iters`` times timed.

    Returns the ``iters`` wall times in seconds. ``clock`` returns nanoseconds;
    it is a parameter only so tests can use a fake clock.
    """
    if iters < 1:
        raise ValueError("iters must be >= 1")
    for _ in range(warmup):
        fn()
    gc.collect()
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        times = []
        for _ in range(iters):
            start = clock()
            fn()
            times.append((clock() - start) * 1e-9)
    finally:
        if gc_was_enabled:
            gc.enable()
    return times


def _make_call(model, inputs):
    if isinstance(inputs, dict):
        def call():
            with torch.inference_mode():
                return model(**inputs)
    else:
        def call():
            with torch.inference_mode():
                return model(*inputs)
    return call


def compare(models: dict[str, Callable], make_inputs: Callable[[int], dict | tuple],
            batch_sizes=DEFAULT_BATCH_SIZES, threads: int = DEFAULT_THREADS,
            warmup: int = DEFAULT_WARMUP, iters: int = DEFAULT_ITERS,
            repeats: int = 1) -> dict[str, list[Stats]]:
    """Benchmark several model variants on identical inputs, interleaved.

    Order: for each repeat, for each batch size, every variant in turn. On a
    noisy machine this matters: if variant A ran for five minutes and then
    variant B, a slowdown of the machine in between would look like a
    difference between A and B. Interleaving gives both the same conditions.

    ``make_inputs(batch_size)`` returns a tuple of positional inputs or a dict of
    keyword inputs; inputs are built once per batch size, outside the timer.
    Returns {variant: [Stats per batch size]}; each Stats pools all repeats and
    keeps every repeat's median for the run-to-run spread.
    """
    torch.set_num_threads(threads)
    for m in models.values():
        if isinstance(m, torch.nn.Module):
            m.eval()
    inputs = {bs: make_inputs(bs) for bs in batch_sizes}
    times: dict[str, dict[int, list[list[float]]]] = {
        name: {bs: [] for bs in batch_sizes} for name in models}
    for _ in range(repeats):
        for bs in batch_sizes:
            for name, model in models.items():
                times[name][bs].append(time_fn(_make_call(model, inputs[bs]), warmup, iters))
    return {
        name: [summarize([t for rep in per_bs[bs] for t in rep], bs,
                         per_bs[bs] if repeats > 1 else None) for bs in batch_sizes]
        for name, per_bs in times.items()
    }


def benchmark(model: torch.nn.Module, make_inputs: Callable[[int], dict | tuple],
              batch_sizes=DEFAULT_BATCH_SIZES, threads: int = DEFAULT_THREADS,
              warmup: int = DEFAULT_WARMUP, iters: int = DEFAULT_ITERS,
              repeats: int = 1) -> list[Stats]:
    """Benchmark one model at each batch size (see ``compare`` for details).

    With ``repeats > 1`` the whole sweep over batch sizes is run that many
    times, interleaved (1, 8, 32, 1, 8, 32, ...), so slow drift in the machine
    shows up as spread between repeats instead of biasing one batch size.
    """
    return compare({"model": model}, make_inputs, batch_sizes, threads, warmup,
                   iters, repeats)["model"]


def speedup(base: Stats, other: Stats) -> tuple[float, bool]:
    """Return (base median / other median, whether the difference is larger than
    the run-to-run spread of either row). A speedup inside the spread is not a
    measurable difference on this machine."""
    ratio = base.median_ms / other.median_ms
    noise = 1 + max(base.spread_pct, other.spread_pct) / 100
    return ratio, (ratio > noise or ratio < 1 / noise)


# ------------------------------------------------------- inputs per workload

def vision_inputs(batch_size: int) -> tuple[torch.Tensor]:
    """Random images of the ResNet-18 input shape. Values do not affect the
    amount of work a CNN does, so random data times the same as real images."""
    g = torch.Generator().manual_seed(0)
    return (torch.randn(batch_size, 3, 224, 224, generator=g),)


def text_inputs(batch_size: int, seq_len: int = TEXT_SEQ_LEN) -> dict[str, torch.Tensor]:
    """Random token ids, every sequence exactly ``seq_len`` long. Transformer
    cost depends on sequence length, not on which tokens, so the length is fixed
    to make runs comparable. 128 tokens covers every SST-2 validation sentence
    (checked in tests)."""
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(1000, 30000, (batch_size, seq_len), generator=g)
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


# ------------------------------------------------------------------- report

@dataclass
class Run:
    workload: str
    variant: str
    threads: int
    warmup: int
    iters: int  # timed iterations per repeat
    repeats: int
    stats: list[Stats]
    machine: dict = field(default_factory=dict)


def machine_summary() -> dict:
    from optbench.envinfo import _cpuinfo

    return {
        "cpu": _cpuinfo().get("model name", platform.processor()),
        "logical_cpus": os.cpu_count(),
        "torch": torch.__version__,
        "python": platform.python_version(),
    }


def to_markdown(runs: list[Run]) -> str:
    lines = [
        "| Workload | Variant | Batch | Median ms | p95 ms | p95/median | Run-to-run spread | Throughput (items/s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in runs:
        for s in r.stats:
            lines.append(
                f"| {r.workload} | {r.variant} | {s.batch_size} | {s.median_ms:.2f} | "
                f"{s.p95_ms:.2f} | {s.p95_over_median:.2f} | "
                f"{s.spread_pct:.1f}% | {s.throughput:.1f} |"
            )
    m = runs[0].machine
    lines.append("")
    lines.append(f"Machine: {m.get('cpu')}, {m.get('logical_cpus')} logical CPUs; "
                 f"torch {m.get('torch')}; threads={runs[0].threads}, "
                 f"warm-up={runs[0].warmup}, timed iterations={runs[0].iters} x "
                 f"{runs[0].repeats} repeats (interleaved). Run-to-run spread = (slowest - "
                 f"fastest) / fastest of the per-repeat medians.")
    return "\n".join(lines) + "\n"


def save(runs: list[Run], name: str) -> None:
    (RESULTS / "raw").mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "raw" / f"{name}.json", "w") as f:
        json.dump([{**asdict(r)} for r in runs], f, indent=2)
    (RESULTS / f"{name}.md").write_text(to_markdown(runs))


def load_workload(name: str):
    """Return (model, make_inputs) for a workload name."""
    from optbench import workloads as wl

    if name == "resnet18":
        return wl.load_resnet18(), vision_inputs
    if name == "distilbert":
        model, _ = wl.load_distilbert()
        return model, text_inputs
    raise ValueError(f"unknown workload {name!r}")


def main() -> None:
    ap = argparse.ArgumentParser(description="FP32 eager baseline latency/throughput")
    ap.add_argument("--workloads", nargs="+", default=["resnet18", "distilbert"])
    ap.add_argument("--batch-sizes", nargs="+", type=int, default=list(DEFAULT_BATCH_SIZES))
    ap.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    ap.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    ap.add_argument("--iters", type=int, default=DEFAULT_ITERS)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--name", default="m1_fp32_baseline")
    args = ap.parse_args()

    torch.manual_seed(0)
    runs = []
    for w in args.workloads:
        model, make_inputs = load_workload(w)
        stats = benchmark(model, make_inputs, args.batch_sizes, args.threads,
                          args.warmup, args.iters, args.repeats)
        runs.append(Run(w, "fp32 eager", args.threads, args.warmup, args.iters, args.repeats, stats,
                        machine_summary()))
        print(to_markdown(runs[-1:]))
    save(runs, args.name)
    print(f"wrote results/{args.name}.md and results/raw/{args.name}.json")


if __name__ == "__main__":
    main()
