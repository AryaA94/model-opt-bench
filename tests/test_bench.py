"""Tests for the benchmark harness (no downloads needed)."""

import gc

import numpy as np
import pytest
import torch

from optbench import bench


class FakeClock:
    """A clock that advances by a scripted amount on every second call, so each
    timed iteration takes a known duration."""

    def __init__(self, durations_ns):
        self.durations = list(durations_ns)
        self.now = 0
        self.calls = 0

    def __call__(self):
        if self.calls % 2 == 1:  # end of an iteration
            self.now += self.durations.pop(0)
        self.calls += 1
        return self.now


def test_summarize_exact_values():
    times = [0.010, 0.020, 0.030, 0.040, 0.100]  # seconds
    s = bench.summarize(times, batch_size=8)
    assert s.median_ms == pytest.approx(30.0)
    assert s.p95_ms == pytest.approx(np.percentile(times, 95) * 1e3)
    assert s.p95_ms == pytest.approx(88.0)  # linear interpolation between 40 and 100
    assert s.mean_ms == pytest.approx(40.0)
    assert s.min_ms == pytest.approx(10.0)
    assert s.throughput == pytest.approx(8 / 0.030)


def test_median_ignores_one_outlier_but_mean_does_not():
    times = [0.010] * 49 + [1.0]
    s = bench.summarize(times, 1)
    assert s.median_ms == pytest.approx(10.0)
    assert s.mean_ms > 25.0


def test_summarize_rejects_empty():
    with pytest.raises(ValueError):
        bench.summarize([], 1)


def test_time_fn_excludes_warmup_and_uses_clock():
    calls = []
    clock = FakeClock([5_000_000, 7_000_000, 6_000_000])  # 5, 7, 6 ms
    times = bench.time_fn(lambda: calls.append(1), warmup=4, iters=3, clock=clock)
    assert len(calls) == 7           # 4 warm-up + 3 timed calls
    assert times == pytest.approx([0.005, 0.007, 0.006])
    assert clock.calls == 6          # the clock is only read around timed calls


def test_time_fn_pauses_gc_and_restores_it():
    states = []
    bench.time_fn(lambda: states.append(gc.isenabled()), warmup=0, iters=3)
    assert states == [False, False, False]
    assert gc.isenabled()


class Probe(torch.nn.Module):
    """Records the conditions it runs under."""

    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(4, 4)
        self.seen = []

    def forward(self, x):
        self.seen.append((torch.is_inference_mode_enabled(), torch.get_num_threads(),
                          self.training, x.shape[0]))
        return self.lin(x)


def test_benchmark_sets_inference_mode_threads_eval_and_batch_sizes():
    probe = Probe().train()
    stats = bench.benchmark(probe, lambda bs: (torch.zeros(bs, 4),), batch_sizes=(1, 8, 32),
                            threads=2, warmup=2, iters=3)
    assert [s.batch_size for s in stats] == [1, 8, 32]
    assert all(s.iters == 3 for s in stats)
    assert len(probe.seen) == 3 * (2 + 3)
    assert all(inf and threads == 2 and not training for inf, threads, training, _ in probe.seen)
    assert [b for *_, b in probe.seen] == [1] * 5 + [8] * 5 + [32] * 5


def test_benchmark_accepts_keyword_inputs():
    class KW(torch.nn.Module):
        def forward(self, input_ids, attention_mask):
            return input_ids * attention_mask

    stats = bench.benchmark(KW(), bench.text_inputs, batch_sizes=(2,), warmup=1, iters=2)
    assert stats[0].batch_size == 2


def test_input_shapes_and_determinism():
    (img,) = bench.vision_inputs(8)
    assert img.shape == (8, 3, 224, 224)
    assert torch.equal(img, bench.vision_inputs(8)[0])
    t = bench.text_inputs(4)
    assert t["input_ids"].shape == (4, bench.TEXT_SEQ_LEN)
    assert torch.equal(t["input_ids"], bench.text_inputs(4)["input_ids"])


def test_trivial_model_gives_stable_results():
    """On a fixed small workload the harness should give a consistent median.
    Bounds are loose on purpose: CI runners are shared and noisy."""
    model = torch.nn.Sequential(torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Linear(256, 256))
    make = lambda bs: (torch.randn(bs, 256),)
    a = bench.benchmark(model, make, batch_sizes=(8,), threads=1, warmup=20, iters=200)[0]
    b = bench.benchmark(model, make, batch_sizes=(8,), threads=1, warmup=20, iters=200)[0]
    assert a.min_ms <= a.median_ms <= a.p95_ms <= a.max_ms
    assert 0.5 < a.median_ms / b.median_ms < 2.0
    assert a.p95_over_median < 5.0


def test_repeats_are_interleaved_pooled_and_spread_reported():
    probe = Probe()
    stats = bench.benchmark(probe, lambda bs: (torch.zeros(bs, 4),), batch_sizes=(1, 8),
                            threads=1, warmup=1, iters=2, repeats=3)
    # Order of calls: (1: 1 warm-up + 2 timed), (8: 1 + 2), repeated 3 times.
    assert [b for *_, b in probe.seen] == ([1] * 3 + [8] * 3) * 3
    assert all(s.iters == 6 for s in stats)
    assert all(len(s.repeat_medians_ms) == 3 for s in stats)


def test_spread_pct():
    s = bench.summarize([0.01, 0.01, 0.012, 0.012], 1, repeats=[[0.01, 0.01], [0.012, 0.012]])
    assert s.repeat_medians_ms == pytest.approx([10.0, 12.0])
    assert s.spread_pct == pytest.approx(20.0)
    assert bench.summarize([0.01], 1).spread_pct == 0.0


def test_compare_interleaves_variants_within_each_repeat():
    order = []

    class Tag(torch.nn.Module):
        def __init__(self, tag):
            super().__init__()
            self.tag = tag

        def forward(self, x):
            order.append((self.tag, x.shape[0]))
            return x

    res = bench.compare({"a": Tag("a"), "b": Tag("b")}, lambda bs: (torch.zeros(bs, 2),),
                        batch_sizes=(1, 4), threads=1, warmup=0, iters=1, repeats=2)
    assert order == [("a", 1), ("b", 1), ("a", 4), ("b", 4)] * 2
    assert set(res) == {"a", "b"} and [s.batch_size for s in res["a"]] == [1, 4]


def test_speedup_inside_noise_is_not_significant():
    base = bench.summarize([0.010] * 4, 1, repeats=[[0.010] * 2, [0.012] * 2])  # 20 % spread
    fast = bench.summarize([0.009] * 4, 1, repeats=[[0.009] * 2, [0.009] * 2])
    ratio, significant = bench.speedup(base, fast)
    assert ratio == pytest.approx(0.010 / 0.009) and not significant
    much_faster = bench.summarize([0.002] * 4, 1, repeats=[[0.002] * 2, [0.002] * 2])
    assert bench.speedup(base, much_faster) == (pytest.approx(5.0), True)
