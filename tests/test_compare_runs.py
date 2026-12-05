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


def test_headlines_present_when_variants_exist(tmp_path):
    for name, f32c, i8c in (("old", 8.0, 2.0), ("new", 9.0, 3.0)):
        d = tmp_path / name / "raw"
        d.mkdir(parents=True)
        mk = lambda v, m: {"variant": v, "correct": 1, "changed": 0, "stats": [{"batch_size": 1, "median_ms": m}]}
        (d / "m3_quantization.json").write_text(json.dumps({
            "resnet18": [mk("fp32 compiled", f32c), mk("int8 static, compiled", i8c)],
            "distilbert": [mk("fp32 eager", 4.0), mk("int8 dynamic, eager", 2.0)]}))
    md = compare_runs.compare(tmp_path / "old", tmp_path / "new")
    assert "| ResNet-18 INT8 compiled vs FP32 compiled (bs 1, 8, 32) | 4.00x | 3.00x |" in md
