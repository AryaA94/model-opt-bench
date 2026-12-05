### Numerical check (1024 x 768, float32)

| Comparison | Max abs difference |
|---|---:|
| fused vs unfused PyTorch | 9.54e-07 |
| fused vs float64 reference | 8.00e-07 |
| unfused PyTorch vs float64 reference | 7.97e-07 |

### Speed

| Rows x 768 | MB per tensor | Unfused ms | Fused C++ ms | torch.compile ms | Fused vs unfused | torch.compile vs unfused | Fused vs torch.compile | Fused GB/s | Copy GB/s | Fused as % of copy |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 0.4 | 0.047 | 0.039 | 0.042 | 1.21x (noise) | 1.11x | 1.09x (noise) | 30.2 | 74.2 | 41 % |
| 1024 | 3.1 | 0.370 | 0.569 | 0.285 | 0.65x | 1.30x (noise) | 0.50x | 16.6 | 153.4 | 11 % |
| 8192 | 25.2 | 9.773 | 4.339 | 2.464 | 2.25x | 3.97x | 0.57x | 17.4 | 70.1 | 25 % |
| 65536 | 201.3 | 77.825 | 119.296 | 61.296 | 0.65x | 1.27x | 0.51x | 5.1 | 10.8 | 47 % |
| 131072 | 402.7 | 164.556 | 235.062 | 116.405 | 0.70x | 1.41x | 0.50x | 5.1 | 11.3 | 46 % |

Machine: Intel(R) Xeon(R) Processor @ 2.10GHz, 4 logical CPUs; torch 2.15.0+cpu; threads=4; warm-up=10, timed iterations=50 x 3 interleaved repeats. Speedup = ratio of medians; "(noise)" = inside the run-to-run spread. GB/s uses the minimum traffic: 3 tensors for add+LayerNorm, 2 for copy.

#### Latency detail

| Variant | Rows | Median ms | p95 ms | Run-to-run spread |
|---|---:|---:|---:|---:|
| unfused eager (add, then layer_norm) | 128 | 0.047 | 0.072 | 4.4 % |
| unfused eager (add, then layer_norm) | 1024 | 0.370 | 0.743 | 45.0 % |
| unfused eager (add, then layer_norm) | 8192 | 9.773 | 11.524 | 8.1 % |
| unfused eager (add, then layer_norm) | 65536 | 77.825 | 95.762 | 9.3 % |
| unfused eager (add, then layer_norm) | 131072 | 164.556 | 194.764 | 16.8 % |
| fused C++ extension | 128 | 0.039 | 0.079 | 34.1 % |
| fused C++ extension | 1024 | 0.569 | 0.719 | 19.7 % |
| fused C++ extension | 8192 | 4.339 | 6.992 | 10.4 % |
| fused C++ extension | 65536 | 119.296 | 141.367 | 3.0 % |
| fused C++ extension | 131072 | 235.062 | 268.365 | 2.9 % |
| torch.compile of unfused | 128 | 0.042 | 0.089 | 7.2 % |
| torch.compile of unfused | 1024 | 0.285 | 0.499 | 69.1 % |
| torch.compile of unfused | 8192 | 2.464 | 3.518 | 17.7 % |
| torch.compile of unfused | 65536 | 61.296 | 77.587 | 4.1 % |
| torch.compile of unfused | 131072 | 116.405 | 140.234 | 3.1 % |
| copy (bandwidth reference) | 128 | 0.011 | 0.026 | 29.4 % |
| copy (bandwidth reference) | 1024 | 0.041 | 0.122 | 37.1 % |
| copy (bandwidth reference) | 8192 | 0.717 | 1.047 | 15.0 % |
| copy (bandwidth reference) | 65536 | 37.312 | 44.538 | 10.1 % |
| copy (bandwidth reference) | 131072 | 71.458 | 80.721 | 1.7 % |
