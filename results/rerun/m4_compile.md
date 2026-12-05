#### ResNet-18

| Variant | First-call time, all batch sizes (s) | Max abs logit diff vs eager | Max rel diff | Predictions changed vs eager | Median ms (bs 1) | Median ms (bs 8) | Median ms (bs 32) | Speedup (bs 1) | Speedup (bs 8) | Speedup (bs 32) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| eager | 0.5 | 0.00e+00 | 0.00e+00 | 0 / 3825 | 18.44 | 102.33 | 396.05 | baseline | baseline | baseline |
| compiled | 10.0 | 1.14e-05 | 4.60e-07 | 0 / 3825 | 16.25 | 74.20 | 301.22 | 1.14x (noise) | 1.38x | 1.31x |
| compiled + freezing | 11.0 | 1.14e-05 | 4.60e-07 | 0 / 3825 | 16.31 | 82.81 | 282.46 | 1.13x (noise) | 1.24x (noise) | 1.40x |

| Variant | Batch | Median ms | p95 ms | Run-to-run spread | Throughput (items/s) |
|---|---:|---:|---:|---:|---:|
| eager | 1 | 18.44 | 25.98 | 18.6 % | 54.2 |
| eager | 8 | 102.33 | 124.40 | 9.0 % | 78.2 |
| eager | 32 | 396.05 | 463.09 | 3.1 % | 80.8 |
| compiled | 1 | 16.25 | 21.02 | 20.6 % | 61.6 |
| compiled | 8 | 74.20 | 97.85 | 10.3 % | 107.8 |
| compiled | 32 | 301.22 | 378.63 | 23.9 % | 106.2 |
| compiled + freezing | 1 | 16.31 | 21.56 | 25.9 % | 61.3 |
| compiled + freezing | 8 | 82.81 | 105.15 | 37.1 % | 96.6 |
| compiled + freezing | 32 | 282.46 | 348.88 | 14.3 % | 113.3 |

#### DistilBERT

| Variant | First-call time, all batch sizes (s) | Max abs logit diff vs eager | Max rel diff | Predictions changed vs eager | Median ms (bs 1) | Median ms (bs 8) | Median ms (bs 32) | Speedup (bs 1) | Speedup (bs 8) | Speedup (bs 32) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| eager | 1.4 | 0.00e+00 | 0.00e+00 | 0 / 872 | 39.97 | 227.86 | 905.67 | baseline | baseline | baseline |
| compiled | 9.2 | 1.05e-05 | 2.19e-06 | 0 / 872 | 39.37 | 233.35 | 903.72 | 1.02x (noise) | 0.98x (noise) | 1.00x (noise) |
| compiled + freezing | 10.4 | 1.05e-05 | 2.19e-06 | 0 / 872 | 37.94 | 221.17 | 878.03 | 1.05x (noise) | 1.03x | 1.03x (noise) |

| Variant | Batch | Median ms | p95 ms | Run-to-run spread | Throughput (items/s) |
|---|---:|---:|---:|---:|---:|
| eager | 1 | 39.97 | 63.74 | 21.7 % | 25.0 |
| eager | 8 | 227.86 | 297.53 | 1.8 % | 35.1 |
| eager | 32 | 905.67 | 1061.53 | 5.6 % | 35.3 |
| compiled | 1 | 39.37 | 56.94 | 27.2 % | 25.4 |
| compiled | 8 | 233.35 | 302.78 | 13.3 % | 34.3 |
| compiled | 32 | 903.72 | 1033.93 | 4.8 % | 35.4 |
| compiled + freezing | 1 | 37.94 | 52.80 | 11.6 % | 26.4 |
| compiled + freezing | 8 | 221.17 | 291.47 | 2.8 % | 36.2 |
| compiled + freezing | 32 | 878.03 | 1083.94 | 9.0 % | 36.4 |

Machine: Intel(R) Xeon(R) Processor @ 2.10GHz, 4 logical CPUs; torch 2.15.0+cpu; threads=4; warm-up=10, timed iterations=50 x 3 interleaved repeats. Speedup = eager median / variant median; "(noise)" = inside the run-to-run spread.
