# model-opt-bench

Benchmarking and optimizing two small PyTorch models on a **CPU**: INT8
post-training quantization, `torch.compile`, and a hand-written fused C++
operator, each measured for speed *and* accuracy. This is a student portfolio
project. The models are small (ResNet-18, DistilBERT) and every number here was
measured on **one 4-core cloud virtual machine** (details in
[`docs/environment.md`](docs/environment.md)), not on production or datacenter
hardware.

> Status: work in progress. Milestones 0 to 3 (setup, benchmark harness, accuracy baseline,
> INT8 quantization) are done; results sections are filled in as each milestone lands.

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
