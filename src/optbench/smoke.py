"""M0 smoke test: one real inference run per workload.

Usage: ``python -m optbench.smoke``

Runs ResNet-18 on the first evaluation image of each Imagenette class and
DistilBERT on the first 8 SST-2 validation sentences, and prints what each
model predicted next to the true label. This only shows that the models load
and run; accuracy is measured properly in M2.
"""

from __future__ import annotations

import torch

from optbench import workloads as wl


def run_vision() -> tuple[int, int]:
    from torchvision.models import ResNet18_Weights

    names = ResNet18_Weights.IMAGENET1K_V1.meta["categories"]
    model = wl.load_resnet18()
    _, evaluation = wl.imagenette_split(wl.imagenette_records())
    picks = []
    for label in range(len(wl.IMAGENETTE_CLASSES)):
        picks.append(next(r for r in evaluation if r.label == label))
    images = wl.load_images([r.row for r in picks])
    batch = torch.stack([wl.imagenet_transform()(im) for im in images])
    with torch.inference_mode():
        pred = model(batch).argmax(dim=1).tolist()
    print(f"ResNet-18 on {len(picks)} Imagenette images (input {tuple(batch.shape)}):")
    correct = 0
    for r, p in zip(picks, pred):
        ok = p == r.imagenet_label
        correct += ok
        print(f"  {r.filename:<24} true={names[r.imagenet_label]:<18} pred={names[p]:<22} {'OK' if ok else 'WRONG'}")
    return correct, len(picks)


def run_text() -> tuple[int, int]:
    model, tok = wl.load_distilbert()
    sentences, labels = wl.load_sst2()
    sentences, labels = sentences[:8], labels[:8]
    enc = tok(sentences, padding=True, truncation=True, return_tensors="pt")
    with torch.inference_mode():
        pred = model(**enc).logits.argmax(dim=1).tolist()
    names = model.config.id2label
    print(f"DistilBERT-SST2 on {len(sentences)} SST-2 sentences (input {tuple(enc['input_ids'].shape)}):")
    correct = 0
    for s, y, p in zip(sentences, labels, pred):
        correct += y == p
        print(f"  true={names[y]:<8} pred={names[p]:<8} {'OK' if y == p else 'WRONG':<5} {s.strip()[:60]!r}")
    return correct, len(sentences)


def main() -> None:
    torch.manual_seed(0)
    torch.set_num_threads(4)
    print(f"torch {torch.__version__}, threads={torch.get_num_threads()}")
    vc, vn = run_vision()
    tc, tn = run_text()
    print(f"\nSmoke run finished: vision {vc}/{vn} correct, text {tc}/{tn} correct "
          "(tiny samples; not an accuracy measurement).")


if __name__ == "__main__":
    main()
