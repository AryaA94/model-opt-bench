"""Accuracy on the fixed evaluation sets (M2 baseline, reused by M3 and M4).

Usage: ``python -m optbench.accuracy`` writes ``results/m2_accuracy.md``.

Vision: top-1 over all 1000 ImageNet classes on the 3,825 Imagenette
evaluation images (calibration images excluded), plus the same metric on the
subset that comes from the official ImageNet validation set.
Text: accuracy on all 872 SST-2 validation sentences.

Each accuracy comes with a 95 % Wilson score interval, which says how much the
number could move from sampling alone with this many examples. Predictions
per example are kept so that two model variants can be compared example by
example (how many predictions changed), which is far more sensitive than
comparing two accuracies.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from typing import Callable

import torch

from optbench import workloads as wl
from optbench.paths import RESULTS

VISION_BATCH = 64
TEXT_BATCH = 32


@dataclass
class Accuracy:
    name: str
    correct: int
    total: int

    @property
    def value(self) -> float:
        return self.correct / self.total

    @property
    def ci95(self) -> tuple[float, float]:
        return wilson_interval(self.correct, self.total)


def wilson_interval(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95 % Wilson score interval for a binomial proportion k/n."""
    if n == 0:
        raise ValueError("n must be > 0")
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return centre - half, centre + half


# ---------------------------------------------------------------- vision ---

def preprocess_images(records: list[wl.ImageRecord]) -> torch.Tensor:
    """Decode and preprocess images once (float32, N x 3 x 224 x 224) so that
    several model variants can be evaluated on identical inputs."""
    tf = wl.imagenet_transform()
    images = wl.load_images([r.row for r in records])
    return torch.stack([tf(im) for im in images])


@torch.inference_mode()
def predict_logits(model: torch.nn.Module, x: torch.Tensor, batch_size: int = VISION_BATCH) -> torch.Tensor:
    model.eval()
    return torch.cat([model(x[i:i + batch_size]) for i in range(0, len(x), batch_size)])


def vision_predictions(model: Callable, x: torch.Tensor, batch_size: int = VISION_BATCH) -> torch.Tensor:
    return predict_logits(model, x, batch_size).argmax(dim=1)


def vision_accuracies(pred: torch.Tensor, records: list[wl.ImageRecord]) -> list[Accuracy]:
    truth = torch.tensor([r.imagenet_label for r in records])
    hit = pred == truth
    official = torch.tensor([r.from_imagenet_val for r in records])
    return [
        Accuracy("ResNet-18 top-1, all 3,825 eval images", int(hit.sum()), len(records)),
        Accuracy("ResNet-18 top-1, eval images from official ImageNet val only",
                 int(hit[official].sum()), int(official.sum())),
    ]


# ------------------------------------------------------------------ text ---

@torch.inference_mode()
def text_predictions(model: torch.nn.Module, tokenizer, sentences: list[str],
                     batch_size: int = TEXT_BATCH) -> torch.Tensor:
    """Predicted class per sentence. Each batch is padded to its own longest
    sentence, the normal way to run a classifier; padding is masked out."""
    model.eval()
    preds = []
    for i in range(0, len(sentences), batch_size):
        enc = tokenizer(sentences[i:i + batch_size], padding=True, truncation=True,
                        max_length=512, return_tensors="pt")
        preds.append(model(**enc).logits.argmax(dim=1))
    return torch.cat(preds)


def text_accuracy(pred: torch.Tensor, labels: list[int]) -> Accuracy:
    hit = pred == torch.tensor(labels)
    return Accuracy("DistilBERT accuracy, all 872 SST-2 validation sentences", int(hit.sum()), len(labels))


# ---------------------------------------------------------------- report ---

def format_table(rows: list[tuple[str, Accuracy]]) -> str:
    lines = ["| Model variant | Metric | Correct / total | Accuracy | 95 % CI (Wilson) |",
             "|---|---|---:|---:|---|"]
    for variant, a in rows:
        lo, hi = a.ci95
        lines.append(f"| {variant} | {a.name} | {a.correct} / {a.total} | "
                     f"{100 * a.value:.2f} % | {100 * lo:.1f} to {100 * hi:.1f} % |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="FP32 accuracy baseline on the fixed eval sets")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    _, evaluation = wl.imagenette_split(wl.imagenette_records())
    x = preprocess_images(evaluation)
    vision = vision_accuracies(vision_predictions(wl.load_resnet18(), x), evaluation)

    model, tok = wl.load_distilbert()
    sentences, labels = wl.load_sst2()
    text = text_accuracy(text_predictions(model, tok, sentences), labels)

    table = format_table([("fp32 eager", a) for a in [*vision, text]])
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "m2_accuracy.md").write_text(table)
    print(table)
    print("wrote results/m2_accuracy.md")


if __name__ == "__main__":
    main()
