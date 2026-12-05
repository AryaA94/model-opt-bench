| Experiment | Medians compared | New / old: median | Smallest | Largest | Within +/- 10 % | Within +/- 25 % |
|---|---:|---:|---:|---:|---:|---:|
| M1 FP32 baseline | 6 | 0.95 | 0.87 | 0.97 | 83 % | 100 % |
| M3 quantization | 18 | 1.00 | 0.93 | 1.09 | 100 % | 100 % |
| M4 torch.compile | 18 | 1.05 | 1.00 | 1.24 | 61 % | 100 % |
| M5 fused operator | 20 | 1.00 | 0.69 | 1.21 | 75 % | 95 % |

| Headline speedup | Old run | New run |
|---|---|---|
| ResNet-18 INT8 compiled vs FP32 compiled (bs 1, 8, 32) | 3.56x, 6.78x, 7.95x | 3.32x, 6.38x, 8.29x |
| DistilBERT dynamic INT8 vs FP32 eager (bs 1, 8, 32) | 1.29x, 2.12x, 1.83x | 1.33x, 2.08x, 1.89x |
| ResNet-18 compiled + freezing vs eager (bs 1, 8, 32) | 1.09x, 1.18x, 1.26x | 1.13x, 1.24x, 1.40x |
| DistilBERT compiled + freezing vs eager (bs 1, 8, 32) | 1.10x, 1.04x, 1.03x | 1.05x, 1.03x, 1.03x |
| Fused add+LayerNorm vs unfused (128 ... 131,072 rows) | 3.09x, 2.01x, 8.04x, 1.77x, 1.86x | 2.61x, 1.83x, 8.93x, 1.85x, 1.86x |

| Deterministic result | Identical in both runs |
|---|---|
| M2 accuracy table | yes |
| M3 accuracies and changed predictions | yes |
| M4 changed predictions | yes |
