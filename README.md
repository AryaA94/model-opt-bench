# model-opt-bench

Benchmarking and optimizing two small PyTorch models on a **CPU**: INT8
post-training quantization, `torch.compile`, and a hand-written fused C++
operator, each measured for speed *and* accuracy. This is a student portfolio
project. The models are small (ResNet-18, DistilBERT) and every number here was
measured on **one 4-core cloud virtual machine** (details in
[`docs/environment.md`](docs/environment.md)), not on production or datacenter
hardware.

> Status: work in progress. Milestones 0 to 5 are done (setup, benchmark harness, accuracy
> baseline, INT8 quantization, torch.compile, fused C++ operator); results sections are filled in as each milestone lands.

## Quickstart

Linux or WSL2 (Ubuntu 24.04), Python 3.11+, `g++`, `make`:

```bash
git clone https://github.com/AryaA94/model-opt-bench && cd model-opt-bench
make setup      # .venv with pinned CPU-only PyTorch
make download   # ~780 MB of models and data, every file SHA-256 verified
make smoke      # one inference run per workload
```

`make test` runs the unit tests; `make env` writes the hardware and version
record to `docs/environment.md`.

## Workloads

| | Vision | Text |
|---|---|---|
| Model | torchvision ResNet-18, ImageNet-1k weights (`resnet18-f37072fd.pth`) | `distilbert-base-uncased-finetuned-sst-2-english` (pinned commit `714eb0f`) |
| Data | Imagenette validation split: 3,925 ImageNet images, 10 classes (Hugging Face mirror `Multimodal-Fatima/Imagenette_validation`, pinned commit `636d5d9`) | GLUE SST-2 validation split, 872 sentences (`nyu-mll/glue`, pinned commit `bcdcba7`) |
| Task | 1000-way ImageNet classification; correct only if the exact ImageNet class is predicted | Binary sentiment (negative/positive) |
| Subsets | Calibration: first 10 images of each class in file order (100). Evaluation: the remaining 3,825 | Evaluation: all 872 |
| Layers that get quantized | `nn.Conv2d`, `nn.Linear` | `nn.Linear` |

All of this is public data. Nothing is committed to the repo: `make download`
fetches each file from a fixed revision and checks its size and SHA-256
([`src/optbench/manifest.py`](src/optbench/manifest.py)).

## Repository layout

```
src/optbench/   library code (download, workloads, envinfo, smoke, bench, accuracy,
                affine quantizer, ptq, m3/m4 experiments)
tests/          pytest suite; tests marked `data` need `make download`
docs/           environment record and methodology notes
results/        generated result tables (raw JSON under results/raw/ is git-ignored)
.github/        CI: correctness tests only, no downloads or benchmarks
```

## Results

Every table below is produced by the command above it and was measured on the
machine in [`docs/environment.md`](docs/environment.md). How it is measured:
[`docs/methodology.md`](docs/methodology.md).

### FP32 eager baseline (M1)

```bash
.venv/bin/python -m optbench.bench    # ~6 min; writes results/m1_fp32_baseline.md
```

| Workload | Variant | Batch | Median ms | p95 ms | p95/median | Run-to-run spread | Throughput (items/s) |
|---|---|---:|---:|---:|---:|---:|---:|
| resnet18 | fp32 eager | 1 | 18.37 | 23.23 | 1.26 | 30.8% | 54.4 |
| resnet18 | fp32 eager | 8 | 103.72 | 150.55 | 1.45 | 6.6% | 77.1 |
| resnet18 | fp32 eager | 32 | 487.13 | 620.13 | 1.27 | 15.2% | 65.7 |
| distilbert | fp32 eager | 1 | 44.43 | 59.27 | 1.33 | 37.3% | 22.5 |
| distilbert | fp32 eager | 8 | 227.94 | 274.59 | 1.20 | 6.8% | 35.1 |
| distilbert | fp32 eager | 32 | 1041.70 | 1193.16 | 1.15 | 10.0% | 30.7 |

Machine: Intel(R) Xeon(R) Processor @ 2.10GHz, 4 logical CPUs; torch 2.15.0+cpu; threads=4, warm-up=10, timed iterations=50 x 3 repeats (interleaved). Run-to-run spread = (slowest - fastest) / fastest of the per-repeat medians.

Larger batches barely raise throughput here (ResNet-18: 54 to 77 images/s),
which suggests that with 4 threads even batch size 1 keeps the cores fairly busy.
The run-to-run spread column is large: on this shared VM, differences of up to
about a third between repeats of the *same* benchmark happen at batch size 1.

### FP32 accuracy baseline (M2)

```bash
.venv/bin/python -m optbench.accuracy    # ~1.5 min; writes results/m2_accuracy.md
```

| Model variant | Metric | Correct / total | Accuracy | 95 % CI (Wilson) |
|---|---|---:|---:|---|
| fp32 eager | ResNet-18 top-1, all 3,825 eval images | 3093 / 3825 | 80.86 % | 79.6 to 82.1 % |
| fp32 eager | ResNet-18 top-1, eval images from official ImageNet val only | 93 / 129 | 72.09 % | 63.8 to 79.1 % |
| fp32 eager | DistilBERT accuracy, all 872 SST-2 validation sentences | 794 / 872 | 91.06 % | 89.0 to 92.8 % |

Checks against published numbers:

- DistilBERT: 794 / 872 is exactly the accuracy the model card reports for
  this model on SST-2 validation (0.9105504587155964, "verified" on the Hub).
  `tests/test_accuracy.py` asserts it.
- ResNet-18: torchvision reports 69.758 % top-1 on the full ImageNet
  validation set. On the 129 evaluation images that come from that set, this
  run gets 72.09 %, and the 95 % interval (63.8 to 79.1 %) contains 69.758 %.
  On all 3,825 images it gets 80.86 %; the gap is what you would expect if the
  model saw most of those images in training (see Limitations).

These FP32 numbers are the reference for every later comparison. With 3,825
images the interval is about +/- 1.3 points, so later accuracy changes are also
compared prediction by prediction, not only as a percentage.

### INT8 post-training quantization (M3)

```bash
.venv/bin/python -m optbench.m3          # ~15 min; writes results/m3_quantization.md
.venv/bin/python -m optbench.isa_check   # ~1 min; writes results/m3_isa.md
```

The hand-written affine quantizer ([`src/optbench/affine.py`](src/optbench/affine.py))
agrees bit for bit with PyTorch's reference ops, torchao's `quantize_affine`
and the observers' scale and zero-point calculations, and reproduces exactly
the INT8 weights PyTorch stores in the converted ResNet-18
([`tests/test_affine.py`](tests/test_affine.py), [`tests/test_ptq.py`](tests/test_ptq.py)).

### ResNet-18, static INT8 (PT2E, X86InductorQuantizer, 100 calibration images)

| Variant | Size MB | Size vs FP32 | Accuracy | Change (points) | Predictions changed | Median ms (bs 1) | Median ms (bs 8) | Median ms (bs 32) | Throughput bs 32 (items/s) | Speedup (bs 1) | Speedup (bs 8) | Speedup (bs 32) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fp32 eager | 46.8 | 100 % | 80.86 % | +0.00 | 0 / 3825 | 18.39 | 90.85 | 323.38 | 99.0 | baseline | baseline | baseline |
| fp32 compiled | 46.8 | 100 % | 80.86 % | +0.00 | 0 / 3825 | 11.82 | 65.09 | 242.34 | 132.0 | 1.56x | 1.40x | 1.33x |
| int8 static, eager (simulated INT8) | 11.8 | 25 % | 80.84 % | -0.03 | 67 / 3825 | 37.28 | 123.60 | 440.49 | 72.6 | 0.49x | 0.74x | 0.73x |
| int8 static, compiled | 11.8 | 25 % | 80.84 % | -0.03 | 81 / 3825 | 3.32 | 9.59 | 30.50 | 1049.2 | 5.55x | 9.47x | 10.60x |

| ResNet-18 comparison | Speedup (bs 1) | Speedup (bs 8) | Speedup (bs 32) |
|---|---:|---:|---:|
| int8 static, compiled vs fp32 compiled | 3.56x | 6.78x | 7.95x |

### DistilBERT, dynamic INT8 on nn.Linear (torchao)

| Variant | Size MB | Size vs FP32 | Accuracy | Change (points) | Predictions changed | Median ms (bs 1) | Median ms (bs 8) | Median ms (bs 32) | Throughput bs 32 (items/s) | Speedup (bs 1) | Speedup (bs 8) | Speedup (bs 32) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fp32 eager | 267.9 | 100 % | 91.06 % | +0.00 | 0 / 872 | 39.33 | 220.85 | 868.29 | 36.9 | baseline | baseline | baseline |
| int8 dynamic, eager | 138.9 | 52 % | 90.83 % | -0.23 | 4 / 872 | 30.46 | 104.35 | 473.56 | 67.6 | 1.29x | 2.12x | 1.83x |

Machine: Intel(R) Xeon(R) Processor @ 2.10GHz, 4 logical CPUs; torch 2.15.0+cpu; threads=4; warm-up=10, timed iterations=50 x 3 interleaved repeats per variant and batch size. Speedup = FP32 eager median / variant median; "(noise)" means the ratio is inside the run-to-run spread of one of the two rows. Accuracy: ResNet-18 top-1 on the 3,825 Imagenette eval images, DistilBERT on the 872 SST-2 validation sentences. Size: serialized state_dict.

#### Latency detail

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

Which kernels ran (`results/m3_isa.md`):

| Model | oneDNN primitive | Implementation (kernel:ISA) | Calls in one forward pass |
|---|---|---|---:|
| int8 static, compiled | convolution | `brg_conv_fwd:avx10_1_512_amx` | 17 |
| int8 static, compiled | convolution | `brgconv_1x1:avx10_1_512_amx` | 3 |
| int8 static, compiled | matmul | `brg_matmul:avx10_1_512_amx` | 1 |
| fp32 compiled | convolution | `brg_conv_fwd:avx512_core` | 17 |
| fp32 compiled | convolution | `brgconv_1x1:avx512_core` | 3 |

Batch size 8; logged with `ONEDNN_VERBOSE=1`.

What the tables show, and what they do not:

- **ResNet-18 static INT8** is 75 % smaller (46.8 to 11.8 MB) and loses 0.03
  points of top-1 accuracy (80.86 to 80.84 %), well inside the +/- 1.3 point
  sampling interval; 81 of 3,825 predictions changed, in both directions.
- **The INT8 speed comes from the compiled path only.** Run as an exported
  graph in eager mode, the INT8 model is *slower* than FP32 (0.49x to 0.74x):
  it only simulates INT8 by quantizing and dequantizing around FP32 kernels.
  With `torch.compile` and freezing, Inductor swaps those patterns for real
  INT8 oneDNN kernels.
- **Compared fairly** (INT8 compiled against FP32 compiled, so compiling is
  not counted as quantizing), INT8 is 3.56x faster at batch size 1 and 7.95x
  at batch size 32. That is larger than the 2 to 4x often quoted for INT8, and
  the kernel log shows why: the INT8 convolutions run on this Xeon's **AMX**
  matrix units (`avx10_1_512_amx`), which FP32 cannot use (`avx512_core`). On
  a CPU without AMX (most laptops), the INT8 gain would be much smaller. This
  speedup is a property of this CPU as much as of the method.
- **DistilBERT dynamic INT8** shrinks the model to 52 % (embeddings stay FP32,
  which is why it is not 25 %), loses 0.23 points (4 of 872 predictions
  changed) and runs 1.29x to 2.12x faster in eager mode. The gain is smaller
  at batch size 1, where less of the time is spent in the large matrix
  multiplies that INT8 speeds up (a likely explanation, not measured here).
- Medians differ from the M1 table for the same FP32 model (for example
  323 ms here against 487 ms in M1 at batch size 32): the VM was faster during
  this run. That is why every comparison is made inside one interleaved run
  and numbers are never compared across tables.

### torch.compile versus eager (M4)

```bash
.venv/bin/python -m optbench.m4    # ~20 min; writes results/m4_compile.md, m4_profile.md, m4_fusion.md
```

#### ResNet-18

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

#### DistilBERT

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

Top operators by time are in [`results/m4_profile.md`](results/m4_profile.md)
and the fused kernels Inductor generated in
[`results/m4_fusion.md`](results/m4_fusion.md) (full generated code:
`results/raw/m4_code_*.py`, not committed). What they show:

- **Numerics:** compiled logits differ from eager by at most 1.1e-5
  (relative 2e-6 or less), the size of float32 reordering error, and no
  prediction changed on either evaluation set.
- **ResNet-18 gains 1.18x to 1.26x at batch sizes 8 and 32** (batch size 1:
  within noise to 1.09x). 79 % of eager time is in oneDNN convolutions, which
  compiling does not change; Inductor still calls them as library kernels (20
  `extern_kernels.convolution` calls). The gain comes from the remaining
  work: batch norm, ReLU, the residual add and pooling are fused into five
  generated C++ kernels (for example
  `cpp_fused__native_batch_norm_legit_no_training_add_relu`), so their
  intermediate tensors are never written to memory and read back.
- **DistilBERT gains nothing measurable** except 1.10x at batch size 1 with
  freezing. 85 to 87 % of its time is in `aten::addmm` (the 38 linear layers),
  which runs in MKL before and after compiling. Inductor does fuse the cheap
  operations, including `cpp_fused__unsafe_view_add_native_layer_norm`, the
  residual add + LayerNorm that M5 fuses by hand, but those cheap operations
  were only about 4 % of eager time to begin with (GELU 1.8 %, add 0.9 %,
  layer_norm 0.9 % in the profile).
- Compiling costs time up front: 3.3 to 6.7 s of first-call time across the
  three batch sizes here, paid again for every new input shape.

**Operator fusion is a memory-traffic argument.** Each unfused elementwise
operator reads its inputs from memory and writes its output back; the next
operator reads that output again. Fusing them into one loop keeps the
intermediate values in registers or cache, so only the first input and the
last output touch main memory. The arithmetic is the same; the saving is
bytes moved, which is what limits these cheap operations.

### Fused add + LayerNorm C++ operator (M5)

```bash
.venv/bin/python -m optbench.m5    # ~5 min; writes results/m5_fused.md
```

[`src/optbench/csrc/fused_add_layernorm.cpp`](src/optbench/csrc/fused_add_layernorm.cpp)
computes `LayerNorm(x + residual)`, the operation DistilBERT runs after every
attention and feed-forward block, in one pass per row. Tolerance against
unfused PyTorch: atol = rtol = 1e-5 in float32 (reasoning in
[`tests/test_fused.py`](tests/test_fused.py)); measured difference 9.5e-7, and
the fused and unfused results are equally close to a float64 reference.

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

**Is it memory-bound or compute-bound?** Memory-bound, at least once the data
does not fit in cache. Per element the kernel does about 9 floating-point
operations (add, two reductions, normalise, scale, shift) and must move at
least 12 bytes (read x and residual, write y), about 0.75 FLOP per byte. At
131,072 rows that is about 10 GFLOP/s (9 x 100.7 M elements / 87 ms), while
even a conservative compute limit for four cores at 2.1 GHz doing one 8-wide
vector operation per cycle is 67 GFLOP/s. The measurements agree that memory,
not arithmetic, is the limit:

- At the two sizes larger than the 260 MiB L3 cache (65,536 and 131,072
  rows), fused is 1.77x and 1.86x faster than unfused. Counting traffic:
  unfused moves 5N floats (read 2N, write the sum, read it back, write y) and
  fused moves 3N, a ratio of 1.67; counting the extra read a CPU does before
  writing a cache line (write-allocate), it is 7N against 4N = 1.75. The
  measured speedup matches the traffic ratio, as expected if traffic is what
  limits it.
- At those sizes the fused kernel moves 13.6 to 13.9 GB/s, the same order as
  a plain tensor copy (10.6 to 10.8 GB/s; both low, probably because a 4-vCPU
  VM gets a small share of the host's memory bandwidth). With the data in
  cache (128 and 1,024 rows) the same kernel reaches about 70 GB/s.
- Inductor's own fused kernel (`torch.compile`) is also faster than unfused,
  but the hand-written one is 1.37x faster than it at the large sizes. Why was
  not investigated (it may use a different reduction or threading strategy).

What the numbers do **not** show:

- The 8.04x at 8,192 rows is not a fusion effect: unfused is unusually slow
  at that size (11.1 ms, about 5x what it takes per row at 1,024 rows) for
  reasons not investigated here.
- The "fused as % of copy" column exceeds 100 % at the largest sizes, so a
  `clone()` is not a true bandwidth ceiling on this VM (allocation and
  write-allocate costs differ between the two). Treat the column as a rough
  comparison only.
- **The first version was slower than unfused PyTorch** (0.65x at 1,024 and
  65,536 rows; kept in
  [`results/m5_fused_v1_single_thread.md`](results/m5_fused_v1_single_thread.md)).
  It was compiled without `-fopenmp`, so the `#pragma omp parallel` inside
  `at::parallel_for` was silently ignored and the kernel ran on one thread
  while PyTorch used four. A regression test now checks that four threads
  really execute the kernel.

### GPU kernel in Triton (M6, optional): not run

This machine has no GPU, so **there are no GPU numbers in this repo.** What
exists:

- [`src/optbench/triton_add_layernorm.py`](src/optbench/triton_add_layernorm.py):
  the same fused add + LayerNorm as a Triton kernel (one program per row).
- Its logic is tested on CPU with Triton's interpreter (`TRITON_INTERPRET=1`,
  [`tests/test_triton_kernel.py`](tests/test_triton_kernel.py)) against
  unfused PyTorch at the same tolerance as M5. The interpreter checks indexing,
  masking and reductions; it says nothing about GPU speed.
- [`notebooks/m6_triton_colab.ipynb`](notebooks/m6_triton_colab.ipynb): a
  Colab notebook that checks correctness on the GPU and benchmarks unfused
  PyTorch, `torch.compile` and the Triton kernel, reporting effective
  bandwidth against the GPU's published peak. Colab assigns different GPUs in
  different sessions; the notebook prints the model, and results from two
  GPUs must not be compared.

## Limitations

- **One machine, a VM.** All numbers come from a 4-core cloud VM whose CPU has
  AVX-512 VNNI and AMX-INT8. Speedups, INT8 speedups especially, will be
  different on a laptop CPU. Other tenants on the physical host can add timing
  noise.
- **Noisy timing.** The same benchmark repeated three times gave medians up to
  37 % apart at batch size 1. Later comparisons interleave the variants in one
  process, and differences inside that spread are not claimed as speedups.
- **Imagenette overlaps ResNet-18's training data.** 3,791 of the 3,925
  Imagenette validation images use ImageNet *training*-set file names, so the
  pretrained model has probably seen them; only 134 come from the official
  ImageNet validation set. Absolute accuracy on this set is therefore
  optimistic. It is used to measure accuracy *changes* between model variants,
  which is still valid, and accuracy on the 134 official-validation images is
  reported separately.
- **INT8 results are AMX-specific.** The large static-INT8 speedup depends on
  AMX-INT8 hardware (shown in `results/m3_isa.md`); it does not carry over to
  CPUs without it.
- **No GPU results.** M6 is written and its logic is tested in Triton's CPU
  interpreter, but it has not been run on a GPU.
- **One fused operator, float32, CPU only.** No backward pass, no half
  precision, and it is not plugged into DistilBERT (where add + LayerNorm is
  about 2 % of eager time, so whole-model gains would be small).
- **Bandwidth ceiling is estimated, not published.** The VM does not report
  its memory configuration; the copy benchmark is the only reference.
- **Only two quantization recipes.** Default x86 quantizer settings and 100
  calibration images; no comparison of observers, calibration sizes or
  per-layer sensitivity.
- **Third-party dataset mirror.** The Imagenette file is a community mirror on
  Hugging Face, not the fast.ai original, and it was not compared byte for byte
  with the original archive. What is checked: it has 3,925 images, the
  published size of the Imagenette validation split, and every image named
  after an ImageNet class (3,791) carries the matching label
  (`tests/test_workloads.py`).

## License

MIT, see [LICENSE](LICENSE).
