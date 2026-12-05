import json

from optbench import compare_runs


def _write(d, m1_median, correct):
    (d / "raw").mkdir(parents=True)
    (d / "raw" / "m1_fp32_baseline.json").write_text(json.dumps(
        [{"workload": "resnet18", "stats": [{"batch_size": 1, "median_ms": m1_median}]}]))
    (d / "raw" / "m3_quantization.json").write_text(json.dumps(
        {"resnet18": [{"variant": "fp32", "correct": correct, "changed": 0,
                       "stats": [{"batch_size": 1, "median_ms": 5.0}]}], "distilbert": []}))
    (d / "m2_accuracy.md").write_text("| x |\n")


def test_compare_reports_ratios_and_flags_accuracy_differences(tmp_path):
    _write(tmp_path / "old", 10.0, 100)
    _write(tmp_path / "new", 12.0, 99)
    md = compare_runs.compare(tmp_path / "old", tmp_path / "new")
    assert "| M1 FP32 baseline | 1 | 1.20 | 1.20 | 1.20 | 0 % | 100 % |" in md
    assert "| M2 accuracy table | yes |" in md
    assert "| M3 accuracies and changed predictions | NO |" in md
