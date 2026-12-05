"""Every file this project downloads, pinned by URL revision and SHA-256.

Hugging Face URLs point at a fixed commit (not ``main``), so the bytes cannot
change under us. For Hugging Face LFS files the SHA-256 below is the one the
Hub itself publishes for the file; for the small non-LFS files it was computed
once from the pinned revision. The ResNet-18 checksum starts with the same
eight hex digits (``f37072fd``) that torchvision embeds in the file name.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Asset:
    dest: str  # path relative to the artifacts directory
    url: str
    sha256: str
    size: int  # bytes


_DISTILBERT_REPO = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
_DISTILBERT_REV = "714eb0fa89d2f80546fda750413ed43d93601a13"
_DISTILBERT_URL = f"https://huggingface.co/{_DISTILBERT_REPO}/resolve/{_DISTILBERT_REV}"

_GLUE_REV = "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c"
_IMAGENETTE_REPO = "Multimodal-Fatima/Imagenette_validation"
_IMAGENETTE_REV = "636d5d94835a9634dbf7bb4d7e8953be06cbd7b8"

ASSETS: tuple[Asset, ...] = (
    # Vision model: torchvision ResNet-18, ImageNet-1k weights (IMAGENET1K_V1).
    Asset(
        dest="models/resnet18-f37072fd.pth",
        url="https://download.pytorch.org/models/resnet18-f37072fd.pth",
        sha256="f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec",
        size=46_830_571,
    ),
    # Vision data: Imagenette validation split (3,925 ImageNet images, 10 classes).
    Asset(
        dest="data/imagenette_validation.parquet",
        url=(
            f"https://huggingface.co/datasets/{_IMAGENETTE_REPO}/resolve/{_IMAGENETTE_REV}"
            "/data/validation-00000-of-00001-b518380f1876c09a.parquet"
        ),
        sha256="a32415d9b329fb5f895450aa14136e846cab83b4060150eedb7d45c1282e9da5",
        size=463_110_033,
    ),
    # Text model: DistilBERT fine-tuned on SST-2 (binary sentiment).
    Asset(
        dest="models/distilbert-sst2/config.json",
        url=f"{_DISTILBERT_URL}/config.json",
        sha256="582122c8f414793d131e10022ce9ba04e3811a9da6389137ee2f18665b4f4d15",
        size=629,
    ),
    Asset(
        dest="models/distilbert-sst2/tokenizer_config.json",
        url=f"{_DISTILBERT_URL}/tokenizer_config.json",
        sha256="5ab9097b4149371c5fd52b2d6e26cb6f9c07c0d19fcfdda895b1adad6b57c3e0",
        size=48,
    ),
    Asset(
        dest="models/distilbert-sst2/vocab.txt",
        url=f"{_DISTILBERT_URL}/vocab.txt",
        sha256="07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
        size=231_508,
    ),
    Asset(
        dest="models/distilbert-sst2/model.safetensors",
        url=f"{_DISTILBERT_URL}/model.safetensors",
        sha256="7c3919835e442510166d267fe7cbe847e0c51cd26d9ba07b89a57b952b49b8aa",
        size=267_832_558,
    ),
    # Text data: GLUE SST-2 validation split (872 labelled sentences).
    Asset(
        dest="data/sst2_validation.parquet",
        url=(
            f"https://huggingface.co/datasets/nyu-mll/glue/resolve/{_GLUE_REV}"
            "/sst2/validation-00000-of-00001.parquet"
        ),
        sha256="a1371f3b3a7b0bcefa8388799a9359dc3ce76c349cc0079507a7991364fd2a9b",
        size=72_819,
    ),
)
