# M4: torch.compile vs eager (FP32)

## ResNet-18

| Variant | First-call time, all batch sizes (s) | Max abs logit diff vs eager | Max rel diff | Predictions changed vs eager | Median ms (bs 1) | Median ms (bs 8) | Median ms (bs 32) | Speedup (bs 1) | Speedup (bs 8) | Speedup (bs 32) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| eager | 0.4 | 0.00e+00 | 0.00e+00 | 0 / 3825 | 15.88 | 85.55 | 320.69 | baseline | baseline | baseline |
| compiled | 3.3 | 1.14e-05 | 4.60e-07 | 0 / 3825 | 14.99 | 71.33 | 257.91 | 1.06x (noise) | 1.20x | 1.24x |
| compiled + freezing | 6.7 | 1.14e-05 | 4.60e-07 | 0 / 3825 | 14.59 | 72.55 | 254.02 | 1.09x | 1.18x | 1.26x |

| Variant | Batch | Median ms | p95 ms | Run-to-run spread | Throughput (items/s) |
|---|---:|---:|---:|---:|---:|
| eager | 1 | 15.88 | 18.64 | 8.0 % | 63.0 |
| eager | 8 | 85.55 | 114.35 | 1.6 % | 93.5 |
| eager | 32 | 320.69 | 400.34 | 4.6 % | 99.8 |
| compiled | 1 | 14.99 | 23.70 | 5.3 % | 66.7 |
| compiled | 8 | 71.33 | 93.38 | 6.8 % | 112.1 |
| compiled | 32 | 257.91 | 324.63 | 1.8 % | 124.1 |
| compiled + freezing | 1 | 14.59 | 20.33 | 5.3 % | 68.5 |
| compiled + freezing | 8 | 72.55 | 91.95 | 5.9 % | 110.3 |
| compiled + freezing | 32 | 254.02 | 300.05 | 1.6 % | 126.0 |

## DistilBERT

| Variant | First-call time, all batch sizes (s) | Max abs logit diff vs eager | Max rel diff | Predictions changed vs eager | Median ms (bs 1) | Median ms (bs 8) | Median ms (bs 32) | Speedup (bs 1) | Speedup (bs 8) | Speedup (bs 32) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| eager | 1.3 | 0.00e+00 | 0.00e+00 | 0 / 872 | 39.75 | 226.95 | 887.90 | baseline | baseline | baseline |
| compiled | 3.9 | 1.05e-05 | 2.19e-06 | 0 / 872 | 37.27 | 222.43 | 885.16 | 1.07x (noise) | 1.02x (noise) | 1.00x (noise) |
| compiled + freezing | 6.7 | 1.05e-05 | 2.19e-06 | 0 / 872 | 36.25 | 217.24 | 863.03 | 1.10x | 1.04x (noise) | 1.03x (noise) |

| Variant | Batch | Median ms | p95 ms | Run-to-run spread | Throughput (items/s) |
|---|---:|---:|---:|---:|---:|
| eager | 1 | 39.75 | 54.36 | 3.9 % | 25.2 |
| eager | 8 | 226.95 | 293.57 | 10.1 % | 35.2 |
| eager | 32 | 887.90 | 1079.89 | 10.5 % | 36.0 |
| compiled | 1 | 37.27 | 55.65 | 14.8 % | 26.8 |
| compiled | 8 | 222.43 | 287.48 | 2.2 % | 36.0 |
| compiled | 32 | 885.16 | 1114.66 | 15.7 % | 36.2 |
| compiled + freezing | 1 | 36.25 | 49.99 | 8.4 % | 27.6 |
| compiled + freezing | 8 | 217.24 | 307.55 | 11.3 % | 36.8 |
| compiled + freezing | 32 | 863.03 | 1020.78 | 12.2 % | 37.1 |

Machine: Intel(R) Xeon(R) Processor @ 2.10GHz, 4 logical CPUs; torch 2.15.0+cpu; threads=4; warm-up=10, timed iterations=50 x 3 interleaved repeats. Speedup = eager median / variant median; "(noise)" = inside the run-to-run spread.
