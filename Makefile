PY ?= .venv/bin/python

.PHONY: setup download smoke env test test-ci bench-baseline accuracy quant

setup:  ## create .venv and install pinned dependencies
	python3 -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt
	$(PY) -m pip install -e .

download:  ## fetch models and datasets, verify SHA-256
	$(PY) -m optbench.download

smoke:  ## M0: one inference run per workload
	$(PY) -m optbench.smoke

env:  ## record hardware and versions in docs/environment.md
	$(PY) -m optbench.envinfo --write

test:  ## all tests (data tests are skipped if artifacts are missing)
	$(PY) -m pytest -q

bench-baseline:  ## M1: FP32 eager latency/throughput for both workloads
	$(PY) -m optbench.bench

accuracy:  ## M2: FP32 accuracy on the fixed eval sets
	$(PY) -m optbench.accuracy

quant:  ## M3: INT8 quantization table and kernel ISA check
	$(PY) -m optbench.m3
	$(PY) -m optbench.isa_check

test-ci:  ## correctness tests that need no downloads (what CI runs)
	$(PY) -m pytest -q -m "not data"
