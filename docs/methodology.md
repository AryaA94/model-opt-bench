# Benchmark methodology

Implemented in [`src/optbench/bench.py`](../src/optbench/bench.py) and tested in
[`tests/test_bench.py`](../tests/test_bench.py).

| Step | What | Why |
|---|---|---|
| Fixed threads | `torch.set_num_threads(4)` (all 4 vCPUs) | CPU kernel speed depends on thread count; an unfixed count makes runs incomparable. |
| Eval + inference mode | `model.eval()`, `torch.inference_mode()` | `eval` turns off dropout and freezes batch-norm statistics; `inference_mode` stops autograd from recording and saving tensors for a backward pass. Both change the work done. |
| Inputs built outside the timer | one fixed input per batch size, seeded | Only the forward pass is timed, not data creation. |
| Warm-up | 10 untimed calls per batch size per repeat | First calls pay one-off costs: allocation, oneDNN kernel selection for the shape, cold caches. |
| Many timed iterations | 50 per batch size per repeat, each timed with `time.perf_counter_ns` | One timing is noise; a distribution is a measurement. `perf_counter_ns` is monotonic and high resolution. |
| GC paused | `gc.disable()` during timed calls | A Python garbage collection landing inside one iteration would add an unrelated outlier. |
| Repeats, interleaved | 3 repeats of the sweep 1, 8, 32, 1, 8, 32, ... | Measures run-to-run variation and spreads slow machine drift across batch sizes instead of biasing one. |
| Median and p95 | over all 150 timings per batch size | Latency has a long right tail. The median is the typical call; p95 shows the tail. The mean is in the raw JSON but not used for comparisons: one outlier moves it. |
| Throughput | batch size / median latency | Items per second at that batch size. |
| Fixed text length | 128 tokens per sequence (longest SST-2 validation sentence is 55) | Transformer cost depends on sequence length, not on which tokens. |
| Random inputs | `torch.randn` images, random token ids | These models do the same arithmetic whatever the values, so timing is unaffected. Accuracy (M2) uses real data. |

## Noise on this machine

The machine is a shared cloud VM. The same FP32 benchmark, run three times
back to back, gave per-repeat medians that differed by up to 37 % at batch
size 1 (see the "Run-to-run spread" column in
[`results/m1_fp32_baseline.md`](../results/m1_fp32_baseline.md)). Two
consequences for every later comparison:

1. Variants that are compared with each other are benchmarked **in the same
   process, interleaved**, so they see the same machine conditions.
2. A difference smaller than the run-to-run spread for that row is reported as
   "no measurable difference", not as a speedup.
