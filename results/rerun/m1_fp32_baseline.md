| Workload | Variant | Batch | Median ms | p95 ms | p95/median | Run-to-run spread | Throughput (items/s) |
|---|---|---:|---:|---:|---:|---:|---:|
| resnet18 | fp32 eager | 1 | 17.81 | 24.58 | 1.38 | 27.6% | 56.1 |
| resnet18 | fp32 eager | 8 | 98.85 | 138.51 | 1.40 | 5.8% | 80.9 |
| resnet18 | fp32 eager | 32 | 474.10 | 619.13 | 1.31 | 9.5% | 67.5 |
| distilbert | fp32 eager | 1 | 38.84 | 50.95 | 1.31 | 6.8% | 25.7 |
| distilbert | fp32 eager | 8 | 217.59 | 291.84 | 1.34 | 2.9% | 36.8 |
| distilbert | fp32 eager | 32 | 975.23 | 1163.15 | 1.19 | 4.7% | 32.8 |

Machine: Intel(R) Xeon(R) Processor @ 2.10GHz, 4 logical CPUs; torch 2.15.0+cpu; threads=4, warm-up=10, timed iterations=50 x 3 repeats (interleaved). Run-to-run spread = (slowest - fastest) / fastest of the per-repeat medians.
