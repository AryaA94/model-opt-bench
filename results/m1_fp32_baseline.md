| Workload | Variant | Batch | Median ms | p95 ms | p95/median | Run-to-run spread | Throughput (items/s) |
|---|---|---:|---:|---:|---:|---:|---:|
| resnet18 | fp32 eager | 1 | 18.37 | 23.23 | 1.26 | 30.8% | 54.4 |
| resnet18 | fp32 eager | 8 | 103.72 | 150.55 | 1.45 | 6.6% | 77.1 |
| resnet18 | fp32 eager | 32 | 487.13 | 620.13 | 1.27 | 15.2% | 65.7 |
| distilbert | fp32 eager | 1 | 44.43 | 59.27 | 1.33 | 37.3% | 22.5 |
| distilbert | fp32 eager | 8 | 227.94 | 274.59 | 1.20 | 6.8% | 35.1 |
| distilbert | fp32 eager | 32 | 1041.70 | 1193.16 | 1.15 | 10.0% | 30.7 |

Machine: Intel(R) Xeon(R) Processor @ 2.10GHz, 4 logical CPUs; torch 2.15.0+cpu; threads=4, warm-up=10, timed iterations=50 x 3 repeats (interleaved). Run-to-run spread = (slowest - fastest) / fastest of the per-repeat medians.
