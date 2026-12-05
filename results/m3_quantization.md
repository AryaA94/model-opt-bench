#### ResNet-18, static INT8 (PT2E, X86InductorQuantizer, 100 calibration images)

| Variant | Size MB | Size vs FP32 | Accuracy | Change (points) | Predictions changed | Median ms (bs 1) | Median ms (bs 8) | Median ms (bs 32) | Throughput bs 32 (items/s) | Speedup (bs 1) | Speedup (bs 8) | Speedup (bs 32) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fp32 eager | 46.8 | 100 % | 80.86 % | +0.00 | 0 / 3825 | 18.39 | 90.85 | 323.38 | 99.0 | baseline | baseline | baseline |
| fp32 compiled | 46.8 | 100 % | 80.86 % | +0.00 | 0 / 3825 | 11.82 | 65.09 | 242.34 | 132.0 | 1.56x | 1.40x | 1.33x |
| int8 static, eager (simulated INT8) | 11.8 | 25 % | 80.84 % | -0.03 | 67 / 3825 | 37.28 | 123.60 | 440.49 | 72.6 | 0.49x | 0.74x | 0.73x |
| int8 static, compiled | 11.8 | 25 % | 80.84 % | -0.03 | 81 / 3825 | 3.32 | 9.59 | 30.50 | 1049.2 | 5.55x | 9.47x | 10.60x |

| ResNet-18 comparison | Speedup (bs 1) | Speedup (bs 8) | Speedup (bs 32) |
|---|---:|---:|---:|
| int8 static, compiled vs fp32 compiled | 3.56x | 6.78x | 7.95x |

#### DistilBERT, dynamic INT8 on nn.Linear (torchao)

| Variant | Size MB | Size vs FP32 | Accuracy | Change (points) | Predictions changed | Median ms (bs 1) | Median ms (bs 8) | Median ms (bs 32) | Throughput bs 32 (items/s) | Speedup (bs 1) | Speedup (bs 8) | Speedup (bs 32) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fp32 eager | 267.9 | 100 % | 91.06 % | +0.00 | 0 / 872 | 39.33 | 220.85 | 868.29 | 36.9 | baseline | baseline | baseline |
| int8 dynamic, eager | 138.9 | 52 % | 90.83 % | -0.23 | 4 / 872 | 30.46 | 104.35 | 473.56 | 67.6 | 1.29x | 2.12x | 1.83x |

Machine: Intel(R) Xeon(R) Processor @ 2.10GHz, 4 logical CPUs; torch 2.15.0+cpu; threads=4; warm-up=10, timed iterations=50 x 3 interleaved repeats per variant and batch size. Speedup = FP32 eager median / variant median; "(noise)" means the ratio is inside the run-to-run spread of one of the two rows. Accuracy: ResNet-18 top-1 on the 3,825 Imagenette eval images, DistilBERT on the 872 SST-2 validation sentences. Size: serialized state_dict.

##### Latency detail

| Variant | Batch | Median ms | p95 ms | p95/median | Run-to-run spread | Throughput (items/s) |
|---|---:|---:|---:|---:|---:|---:|
| fp32 eager | 1 | 18.39 | 34.10 | 1.85 | 11.5 % | 54.4 |
| fp32 eager | 8 | 90.85 | 117.01 | 1.29 | 11.0 % | 88.1 |
| fp32 eager | 32 | 323.38 | 388.80 | 1.20 | 4.6 % | 99.0 |
| fp32 compiled | 1 | 11.82 | 19.23 | 1.63 | 37.7 % | 84.6 |
| fp32 compiled | 8 | 65.09 | 81.88 | 1.26 | 12.9 % | 122.9 |
| fp32 compiled | 32 | 242.34 | 296.67 | 1.22 | 4.1 % | 132.0 |
| int8 static, eager (simulated INT8) | 1 | 37.28 | 47.31 | 1.27 | 19.0 % | 26.8 |
| int8 static, eager (simulated INT8) | 8 | 123.60 | 155.60 | 1.26 | 3.0 % | 64.7 |
| int8 static, eager (simulated INT8) | 32 | 440.49 | 544.18 | 1.24 | 2.1 % | 72.6 |
| int8 static, compiled | 1 | 3.32 | 5.34 | 1.61 | 12.3 % | 301.6 |
| int8 static, compiled | 8 | 9.59 | 11.76 | 1.23 | 12.5 % | 833.8 |
| int8 static, compiled | 32 | 30.50 | 44.00 | 1.44 | 21.5 % | 1049.2 |
| DistilBERT fp32 eager | 1 | 39.33 | 48.35 | 1.23 | 9.6 % | 25.4 |
| DistilBERT fp32 eager | 8 | 220.85 | 280.23 | 1.27 | 14.1 % | 36.2 |
| DistilBERT fp32 eager | 32 | 868.29 | 1016.27 | 1.17 | 3.4 % | 36.9 |
| DistilBERT int8 dynamic, eager | 1 | 30.46 | 38.73 | 1.27 | 24.0 % | 32.8 |
| DistilBERT int8 dynamic, eager | 8 | 104.35 | 141.87 | 1.36 | 8.5 % | 76.7 |
| DistilBERT int8 dynamic, eager | 32 | 473.56 | 569.88 | 1.20 | 8.3 % | 67.6 |
