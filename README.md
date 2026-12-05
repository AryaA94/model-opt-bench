# model-opt-bench

Benchmarking and optimizing two small PyTorch models on a **CPU**: INT8
post-training quantization, `torch.compile`, and a hand-written fused C++
operator, each measured for speed *and* accuracy. This is a student portfolio
project. The models are small (ResNet-18, DistilBERT) and every number here was
measured on **one 4-core cloud virtual machine** (details in
[`docs/environment.md`](docs/environment.md)), not on production or datacenter
hardware.

> Status: work in progress. Milestones 0 (setup), 1 (benchmark harness) and 2
> (accuracy baseline) are done; results sections are filled in as each milestone lands.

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
src/optbench/   library code (download, workloads, envinfo, smoke, bench)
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
- **Third-party dataset mirror.** The Imagenette file is a community mirror on
  Hugging Face, not the fast.ai original, and it was not compared byte for byte
  with the original archive. What is checked: it has 3,925 images, the
  published size of the Imagenette validation split, and every image named
  after an ImageNet class (3,791) carries the matching label
  (`tests/test_workloads.py`).

## License

MIT, see [LICENSE](LICENSE).
