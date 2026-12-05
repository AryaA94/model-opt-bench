import pytest
import torch

from optbench import accuracy as acc
from optbench.workloads import ImageRecord


def test_wilson_interval_known_value():
    # 80/100: Wilson 95 % interval is about (0.711, 0.867).
    lo, hi = acc.wilson_interval(80, 100)
    assert lo == pytest.approx(0.7112, abs=1e-3)
    assert hi == pytest.approx(0.8666, abs=1e-3)


def test_wilson_interval_stays_inside_0_1_at_extremes():
    lo, hi = acc.wilson_interval(0, 10)
    assert lo == pytest.approx(0.0, abs=1e-12) and 0 < hi < 0.35
    lo, hi = acc.wilson_interval(10, 10)
    assert 0.65 < lo < 1 and hi == pytest.approx(1.0)


def test_wilson_interval_narrows_with_more_data():
    w_small = acc.wilson_interval(9, 10)
    w_big = acc.wilson_interval(900, 1000)
    assert (w_big[1] - w_big[0]) < (w_small[1] - w_small[0])


class Lookup(torch.nn.Module):
    """'Classifies' by reading the class index stored in the first pixel."""

    def forward(self, x):
        idx = x[:, 0, 0, 0].long()
        return torch.nn.functional.one_hot(idx, 1000).float()


def test_vision_predictions_batches_and_accuracy_counts():
    labels = [0, 217, 482, 491, 701]
    x = torch.zeros(5, 3, 4, 4)
    x[:, 0, 0, 0] = torch.tensor([0, 217, 0, 491, 701], dtype=torch.float)  # one wrong
    pred = acc.vision_predictions(Lookup(), x, batch_size=2)  # forces uneven batches
    assert pred.tolist() == [0, 217, 0, 491, 701]
    records = [ImageRecord(row=i, label=0, imagenet_label=y,
                           filename=("ILSVRC2012_val_1.JPEG" if i < 2 else f"n0_{i}.JPEG"))
               for i, y in enumerate(labels)]
    overall, official = acc.vision_accuracies(pred, records)
    assert (overall.correct, overall.total) == (4, 5)
    assert (official.correct, official.total) == (2, 2)


def test_text_accuracy():
    a = acc.text_accuracy(torch.tensor([1, 0, 1, 1]), [1, 0, 0, 1])
    assert (a.correct, a.total, a.value) == (3, 4, 0.75)


@pytest.mark.data
def test_distilbert_matches_published_sst2_accuracy():
    """The Hugging Face model card for this exact commit reports a verified
    SST-2 validation accuracy of 0.9105504587155964 = 794 / 872."""
    from optbench import workloads as wl

    torch.set_num_threads(4)
    model, tok = wl.load_distilbert()
    sentences, labels = wl.load_sst2()
    a = acc.text_accuracy(acc.text_predictions(model, tok, sentences), labels)
    assert (a.correct, a.total) == (794, 872)
