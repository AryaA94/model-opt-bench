# model-opt-bench

Benchmarking and optimizing two small PyTorch models on a **CPU**: INT8
post-training quantization, `torch.compile`, and a hand-written fused C++
operator, each measured for speed *and* accuracy. This is a student portfolio
project. The models are small (ResNet-18, DistilBERT) and every number here was
measured on **one 4-core cloud virtual machine** (details in
[`docs/environment.md`](docs/environment.md)), not on production or datacenter
hardware.

> Status: work in progress. Milestone 0 (setup) is done; results sections are
> filled in as each milestone lands.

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
src/optbench/   library code (download, workloads, envinfo, smoke)
tests/          pytest suite; tests marked `data` need `make download`
docs/           environment record and methodology notes
.github/        CI: correctness tests only, no downloads or benchmarks
```

## Results

Added from Milestone 1 onward. Every number will come from a command listed
next to it.

## Limitations

- **One machine, a VM.** All numbers come from a 4-core cloud VM whose CPU has
  AVX-512 VNNI and AMX-INT8. Speedups, INT8 speedups especially, will be
  different on a laptop CPU. Other tenants on the physical host can add timing
  noise.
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
