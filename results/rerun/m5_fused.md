#### Numerical check (1024 x 768, float32)

| Comparison | Max abs difference |
|---|---:|
| fused vs unfused PyTorch | 9.54e-07 |
| fused vs float64 reference | 8.00e-07 |
| unfused PyTorch vs float64 reference | 7.97e-07 |

#### Speed

| Rows x 768 | MB per tensor | Unfused ms | Fused C++ ms | torch.compile ms | Fused vs unfused | torch.compile vs unfused | Fused vs torch.compile | Fused GB/s | Copy GB/s | Fused as % of copy |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 0.4 | 0.043 | 0.017 | 0.047 | 2.61x | 0.91x (noise) | 2.85x | 71.2 | 78.1 | 91 % |
| 1024 | 3.1 | 0.296 | 0.162 | 0.300 | 1.83x | 0.98x (noise) | 1.86x | 58.4 | 108.5 | 54 % |
| 8192 | 25.2 | 11.322 | 1.267 | 2.158 | 8.93x | 5.25x | 1.70x | 59.6 | 63.1 | 94 % |
| 65536 | 201.3 | 86.196 | 46.698 | 60.128 | 1.85x | 1.43x | 1.29x | 12.9 | 10.7 | 121 % |
| 131072 | 402.7 | 171.668 | 92.208 | 124.822 | 1.86x | 1.38x | 1.35x | 13.1 | 10.8 | 121 % |

Machine: Intel(R) Xeon(R) Processor @ 2.10GHz, 4 logical CPUs; torch 2.15.0+cpu; threads=4; warm-up=10, timed iterations=50 x 3 interleaved repeats. Speedup = ratio of medians; "(noise)" = inside the run-to-run spread. GB/s uses the minimum traffic: 3 tensors for add+LayerNorm, 2 for copy.

##### Latency detail

| Variant | Rows | Median ms | p95 ms | Run-to-run spread |
|---|---:|---:|---:|---:|
| unfused eager (add, then layer_norm) | 128 | 0.043 | 0.170 | 40.9 % |
| unfused eager (add, then layer_norm) | 1024 | 0.296 | 0.491 | 31.4 % |
| unfused eager (add, then layer_norm) | 8192 | 11.322 | 13.283 | 2.5 % |
| unfused eager (add, then layer_norm) | 65536 | 86.196 | 96.674 | 11.1 % |
| unfused eager (add, then layer_norm) | 131072 | 171.668 | 190.607 | 8.3 % |
| fused C++ extension | 128 | 0.017 | 0.034 | 16.2 % |
| fused C++ extension | 1024 | 0.162 | 0.261 | 5.0 % |
| fused C++ extension | 8192 | 1.267 | 1.812 | 11.5 % |
| fused C++ extension | 65536 | 46.698 | 52.554 | 6.1 % |
| fused C++ extension | 131072 | 92.208 | 107.157 | 4.6 % |
| torch.compile of unfused | 128 | 0.047 | 0.127 | 106.2 % |
| torch.compile of unfused | 1024 | 0.300 | 0.457 | 17.6 % |
| torch.compile of unfused | 8192 | 2.158 | 2.670 | 4.2 % |
| torch.compile of unfused | 65536 | 60.128 | 70.749 | 13.7 % |
| torch.compile of unfused | 131072 | 124.822 | 143.075 | 5.5 % |
| copy (bandwidth reference) | 128 | 0.010 | 0.024 | 6.1 % |
| copy (bandwidth reference) | 1024 | 0.058 | 0.159 | 92.0 % |
| copy (bandwidth reference) | 8192 | 0.798 | 1.205 | 38.6 % |
| copy (bandwidth reference) | 65536 | 37.535 | 45.541 | 12.7 % |
| copy (bandwidth reference) | 131072 | 74.543 | 84.875 | 7.8 % |
