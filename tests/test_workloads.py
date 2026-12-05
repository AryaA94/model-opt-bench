import pytest
import torch
from torchvision.models import ResNet18_Weights

from optbench import workloads as wl

EXPECTED_NAMES = ["tench", "English springer", "cassette player", "chain saw", "church",
                  "French horn", "garbage truck", "gas pump", "golf ball", "parachute"]


def test_imagenette_to_imagenet_mapping_matches_torchvision_names():
    names = ResNet18_Weights.IMAGENET1K_V1.meta["categories"]
    assert [names[i] for i in wl.IMAGENETTE_TO_IMAGENET] == EXPECTED_NAMES


@pytest.mark.data
def test_every_image_label_matches_its_imagenet_synset():
    """Images named after an ImageNet synset (ImageNet train-set naming) must carry
    that synset's label. 134 images are named ILSVRC2012_val_* (official ImageNet
    validation naming); their names do not encode the class, so they cannot be
    checked this way."""
    records = wl.imagenette_records()
    assert len(records) == 3925
    checked, unverifiable = 0, 0
    for r in records:
        if r.filename.startswith("ILSVRC2012_val_"):
            unverifiable += 1
            continue
        assert r.filename.split("_")[0] == wl.IMAGENETTE_CLASSES[r.label][0], r
        checked += 1
    assert (checked, unverifiable) == (3791, 134)


@pytest.mark.data
def test_calibration_and_eval_split_is_disjoint_and_balanced():
    calib, evaluation = wl.imagenette_split(wl.imagenette_records())
    assert len(calib) == wl.CALIB_PER_CLASS * 10
    assert len(evaluation) == 3925 - len(calib)
    assert not {r.row for r in calib} & {r.row for r in evaluation}
    for label in range(10):
        assert sum(r.label == label for r in calib) == wl.CALIB_PER_CLASS


@pytest.mark.data
def test_resnet18_runs_and_outputs_1000_classes():
    model = wl.load_resnet18()
    with torch.inference_mode():
        out = model(torch.zeros(2, 3, 224, 224))
    assert out.shape == (2, 1000)


@pytest.mark.data
def test_sst2_and_distilbert_load():
    sentences, labels = wl.load_sst2()
    assert len(sentences) == len(labels) == 872
    assert set(labels) == {0, 1}
    model, tok = wl.load_distilbert()
    enc = tok(sentences[:2], padding=True, return_tensors="pt")
    with torch.inference_mode():
        assert model(**enc).logits.shape == (2, 2)


@pytest.mark.data
def test_benchmark_seq_len_covers_every_sst2_sentence():
    from optbench.bench import TEXT_SEQ_LEN

    sentences, _ = wl.load_sst2()
    _, tok = wl.load_distilbert()
    longest = max(len(ids) for ids in tok(sentences)["input_ids"])
    assert longest <= TEXT_SEQ_LEN
