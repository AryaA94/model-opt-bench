#### ResNet-18, static INT8 (PT2E, X86InductorQuantizer, 100 calibration images)

| Variant | Size MB | Size vs FP32 | Accuracy | Change (points) | Predictions changed | Median ms (bs 1) | Median ms (bs 8) | Median ms (bs 32) | Throughput bs 32 (items/s) | Speedup (bs 1) | Speedup (bs 8) | Speedup (bs 32) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fp32 eager | 46.8 | 100 % | 80.86 % | +0.00 | 0 / 3825 | 20.05 | 87.08 | 336.09 | 95.2 | baseline | baseline | baseline |
| fp32 compiled | 46.8 | 100 % | 80.86 % | +0.00 | 0 / 3825 | 11.04 | 65.71 | 243.08 | 131.6 | 1.82x | 1.33x | 1.38x |
| int8 static, eager (simulated INT8) | 11.8 | 25 % | 80.84 % | -0.03 | 67 / 3825 | 36.01 | 123.85 | 456.22 | 70.1 | 0.56x | 0.70x | 0.74x |
| int8 static, compiled | 11.8 | 25 % | 80.84 % | -0.03 | 81 / 3825 | 3.33 | 10.30 | 29.33 | 1091.2 | 6.03x | 8.45x | 11.46x |

| ResNet-18 comparison | Speedup (bs 1) | Speedup (bs 8) | Speedup (bs 32) |
|---|---:|---:|---:|
| int8 static, compiled vs fp32 compiled | 3.32x | 6.38x | 8.29x |

#### DistilBERT, dynamic INT8 on nn.Linear (torchao)

| Variant | Size MB | Size vs FP32 | Accuracy | Change (points) | Predictions changed | Median ms (bs 1) | Median ms (bs 8) | Median ms (bs 32) | Throughput bs 32 (items/s) | Speedup (bs 1) | Speedup (bs 8) | Speedup (bs 32) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fp32 eager | 267.9 | 100 % | 91.06 % | +0.00 | 0 / 872 | 40.64 | 222.50 | 864.41 | 37.0 | baseline | baseline | baseline |
| int8 dynamic, eager | 138.9 | 52 % | 90.83 % | -0.23 | 4 / 872 | 30.45 | 107.14 | 457.36 | 70.0 | 1.33x | 2.08x | 1.89x |

Machine: Intel(R) Xeon(R) Processor @ 2.10GHz, 4 logical CPUs; torch 2.15.0+cpu; threads=4; warm-up=10, timed iterations=50 x 3 interleaved repeats per variant and batch size. Speedup = FP32 eager median / variant median; "(noise)" means the ratio is inside the run-to-run spread of one of the two rows. Accuracy: ResNet-18 top-1 on the 3,825 Imagenette eval images, DistilBERT on the 872 SST-2 validation sentences. Size: serialized state_dict.

##### Latency detail

| Variant | Batch | Median ms | p95 ms | p95/median | Run-to-run spread | Throughput (items/s) |
|---|---:|---:|---:|---:|---:|---:|
| fp32 eager | 1 | 20.05 | 30.43 | 1.52 | 43.9 % | 49.9 |
| fp32 eager | 8 | 87.08 | 125.44 | 1.44 | 18.1 % | 91.9 |
| fp32 eager | 32 | 336.09 | 432.37 | 1.29 | 5.3 % | 95.2 |
| fp32 compiled | 1 | 11.04 | 15.50 | 1.40 | 19.8 % | 90.6 |
| fp32 compiled | 8 | 65.71 | 98.49 | 1.50 | 26.5 % | 121.8 |
| fp32 compiled | 32 | 243.08 | 304.41 | 1.25 | 1.0 % | 131.6 |
| int8 static, eager (simulated INT8) | 1 | 36.01 | 43.19 | 1.20 | 2.1 % | 27.8 |
| int8 static, eager (simulated INT8) | 8 | 123.85 | 157.35 | 1.27 | 7.1 % | 64.6 |
| int8 static, eager (simulated INT8) | 32 | 456.22 | 614.09 | 1.35 | 9.1 % | 70.1 |
| int8 static, compiled | 1 | 3.33 | 4.83 | 1.45 | 40.4 % | 300.7 |
| int8 static, compiled | 8 | 10.30 | 16.19 | 1.57 | 37.1 % | 776.4 |
| int8 static, compiled | 32 | 29.33 | 49.20 | 1.68 | 10.7 % | 1091.2 |
| DistilBERT fp32 eager | 1 | 40.64 | 51.77 | 1.27 | 8.7 % | 24.6 |
| DistilBERT fp32 eager | 8 | 222.50 | 290.37 | 1.31 | 3.6 % | 36.0 |
| DistilBERT fp32 eager | 32 | 864.41 | 1023.22 | 1.18 | 5.6 % | 37.0 |
| DistilBERT int8 dynamic, eager | 1 | 30.45 | 39.04 | 1.28 | 9.7 % | 32.8 |
| DistilBERT int8 dynamic, eager | 8 | 107.14 | 128.80 | 1.20 | 3.4 % | 74.7 |
| DistilBERT int8 dynamic, eager | 32 | 457.36 | 549.97 | 1.20 | 4.2 % | 70.0 |
