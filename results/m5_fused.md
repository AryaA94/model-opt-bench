#### Numerical check (1024 x 768, float32)

| Comparison | Max abs difference |
|---|---:|
| fused vs unfused PyTorch | 9.54e-07 |
| fused vs float64 reference | 8.00e-07 |
| unfused PyTorch vs float64 reference | 7.97e-07 |

#### Speed

| Rows x 768 | MB per tensor | Unfused ms | Fused C++ ms | torch.compile ms | Fused vs unfused | torch.compile vs unfused | Fused vs torch.compile | Fused GB/s | Copy GB/s | Fused as % of copy |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 0.4 | 0.052 | 0.017 | 0.048 | 3.09x | 1.07x (noise) | 2.89x | 70.7 | 74.3 | 95 % |
| 1024 | 3.1 | 0.268 | 0.133 | 0.439 | 2.01x | 0.61x (noise) | 3.29x | 70.8 | 102.7 | 69 % |
| 8192 | 25.2 | 11.079 | 1.377 | 2.360 | 8.04x | 4.69x | 1.71x | 54.8 | 72.9 | 75 % |
| 65536 | 201.3 | 78.616 | 44.462 | 60.863 | 1.77x | 1.29x | 1.37x | 13.6 | 10.6 | 129 % |
| 131072 | 402.7 | 161.863 | 86.982 | 118.798 | 1.86x | 1.36x | 1.37x | 13.9 | 10.8 | 128 % |

Machine: Intel(R) Xeon(R) Processor @ 2.10GHz, 4 logical CPUs; torch 2.15.0+cpu; threads=4; warm-up=10, timed iterations=50 x 3 interleaved repeats. Speedup = ratio of medians; "(noise)" = inside the run-to-run spread. GB/s uses the minimum traffic: 3 tensors for add+LayerNorm, 2 for copy.

##### Latency detail

| Variant | Rows | Median ms | p95 ms | Run-to-run spread |
|---|---:|---:|---:|---:|
| unfused eager (add, then layer_norm) | 128 | 0.052 | 0.076 | 8.2 % |
| unfused eager (add, then layer_norm) | 1024 | 0.268 | 0.590 | 36.2 % |
| unfused eager (add, then layer_norm) | 8192 | 11.079 | 13.909 | 12.7 % |
| unfused eager (add, then layer_norm) | 65536 | 78.616 | 99.319 | 10.3 % |
| unfused eager (add, then layer_norm) | 131072 | 161.863 | 191.355 | 12.1 % |
| fused C++ extension | 128 | 0.017 | 0.044 | 19.7 % |
| fused C++ extension | 1024 | 0.133 | 0.245 | 36.8 % |
| fused C++ extension | 8192 | 1.377 | 2.311 | 41.8 % |
| fused C++ extension | 65536 | 44.462 | 54.017 | 12.3 % |
| fused C++ extension | 131072 | 86.982 | 106.339 | 16.0 % |
| torch.compile of unfused | 128 | 0.048 | 0.099 | 31.9 % |
| torch.compile of unfused | 1024 | 0.439 | 0.832 | 162.2 % |
| torch.compile of unfused | 8192 | 2.360 | 3.816 | 39.2 % |
| torch.compile of unfused | 65536 | 60.863 | 74.779 | 4.3 % |
| torch.compile of unfused | 131072 | 118.798 | 151.260 | 11.3 % |
| copy (bandwidth reference) | 128 | 0.011 | 0.029 | 11.5 % |
| copy (bandwidth reference) | 1024 | 0.061 | 0.242 | 292.7 % |
| copy (bandwidth reference) | 8192 | 0.690 | 1.390 | 48.9 % |
| copy (bandwidth reference) | 65536 | 38.117 | 47.225 | 8.9 % |
| copy (bandwidth reference) | 131072 | 74.405 | 96.548 | 31.0 % |
