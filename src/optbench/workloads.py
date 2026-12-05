"""The two workloads: ResNet-18 on Imagenette and DistilBERT on SST-2.

Everything is loaded from files fetched by ``python -m optbench.download``;
nothing here touches the network.

Vision
    Model: torchvision ResNet-18 with ImageNet-1k weights (1000 classes).
    Data:  Imagenette validation split, 3,925 ImageNet images from 10 classes.
    The model still predicts over all 1000 ImageNet classes; a prediction is
    correct only if it is the exact ImageNet class of the image.
    Caveat: 3,791 of the 3,925 images use ImageNet *train*-set file names, so the
    pretrained model has probably seen them; only 134 come from the official
    ImageNet validation set (see ``ImageRecord.from_imagenet_val``). Accuracy on
    this set is therefore optimistic in absolute terms; it is used to measure
    accuracy *changes* between model variants.
    Split: the first ``CALIB_PER_CLASS`` images of each class (in file order)
    are held out for INT8 calibration (M3); the rest are the evaluation set.

Text
    Model: DistilBERT fine-tuned on SST-2 (binary sentiment, 0 = negative).
    Data:  GLUE SST-2 validation split, all 872 sentences.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq
import torch
from PIL import Image

from optbench.paths import ARTIFACTS

# Imagenette label i -> (WordNet synset id, ImageNet-1k class index).
IMAGENETTE_CLASSES: tuple[tuple[str, int], ...] = (
    ("n01440764", 0),    # tench
    ("n02102040", 217),  # English springer
    ("n02979186", 482),  # cassette player
    ("n03000684", 491),  # chain saw
    ("n03028079", 497),  # church
    ("n03394916", 566),  # French horn
    ("n03417042", 569),  # garbage truck
    ("n03425413", 571),  # gas pump
    ("n03445777", 574),  # golf ball
    ("n03888257", 701),  # parachute
)
IMAGENETTE_TO_IMAGENET: tuple[int, ...] = tuple(idx for _, idx in IMAGENETTE_CLASSES)
CALIB_PER_CLASS = 10

RESNET18_WEIGHTS = "models/resnet18-f37072fd.pth"
IMAGENETTE_FILE = "data/imagenette_validation.parquet"
DISTILBERT_DIR = "models/distilbert-sst2"
SST2_FILE = "data/sst2_validation.parquet"


# ---------------------------------------------------------------- vision ---

def load_resnet18(root: Path = ARTIFACTS) -> torch.nn.Module:
    from torchvision.models import resnet18

    model = resnet18(weights=None)
    state = torch.load(root / RESNET18_WEIGHTS, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.eval()


def imagenet_transform():
    """The standard ImageNet eval preprocessing that these weights were trained for:
    resize the short side to 256, center-crop 224, scale to [0, 1], normalize."""
    from torchvision.models import ResNet18_Weights

    return ResNet18_Weights.IMAGENET1K_V1.transforms()


@dataclass(frozen=True)
class ImageRecord:
    row: int            # row in the parquet file
    label: int          # Imagenette label 0..9
    imagenet_label: int  # ImageNet-1k class index
    filename: str       # original ImageNet file name, e.g. n02979186_7492.JPEG

    @property
    def from_imagenet_val(self) -> bool:
        """True for the 134 images named ILSVRC2012_val_*, i.e. taken from the official
        ImageNet validation set, which ResNet-18 was not trained on. The others use
        ImageNet train-set file names and were probably seen in training."""
        return self.filename.startswith("ILSVRC2012_val_")


def imagenette_records(root: Path = ARTIFACTS) -> list[ImageRecord]:
    t = pq.read_table(root / IMAGENETTE_FILE, columns=["label", "image"])
    labels = t["label"].to_pylist()
    paths = t["image"].combine_chunks().field("path").to_pylist()
    return [
        ImageRecord(row=i, label=lab, imagenet_label=IMAGENETTE_TO_IMAGENET[lab], filename=p)
        for i, (lab, p) in enumerate(zip(labels, paths))
    ]


def imagenette_split(records: list[ImageRecord]) -> tuple[list[ImageRecord], list[ImageRecord]]:
    """Return (calibration, evaluation). Calibration = first CALIB_PER_CLASS rows of
    each class in file order. The two sets never overlap."""
    seen = [0] * len(IMAGENETTE_CLASSES)
    calib, evaluation = [], []
    for r in records:
        if seen[r.label] < CALIB_PER_CLASS:
            calib.append(r)
            seen[r.label] += 1
        else:
            evaluation.append(r)
    return calib, evaluation


def load_images(rows: list[int], root: Path = ARTIFACTS) -> list[Image.Image]:
    """Decode the images at the given parquet rows (RGB)."""
    t = pq.read_table(root / IMAGENETTE_FILE, columns=["image"])
    col = t["image"].combine_chunks().field("bytes")
    return [Image.open(io.BytesIO(col[r].as_py())).convert("RGB") for r in rows]


# ------------------------------------------------------------------ text ---

def load_distilbert(root: Path = ARTIFACTS):
    """Return (model, tokenizer) for DistilBERT fine-tuned on SST-2."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    path = root / DISTILBERT_DIR
    from transformers.utils import logging as hf_logging

    hf_logging.disable_progress_bar()
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path)
    return model.eval(), tokenizer


def load_sst2(root: Path = ARTIFACTS) -> tuple[list[str], list[int]]:
    t = pq.read_table(root / SST2_FILE, columns=["sentence", "label"])
    return t["sentence"].to_pylist(), t["label"].to_pylist()
