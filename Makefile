PY ?= .venv/bin/python

.PHONY: setup download smoke env test test-ci bench bench-baseline accuracy quant compile fused help readme

help:  ## list targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | sed 's/:.*## /\t/'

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

readme:  ## copy result tables into README.md
	$(PY) -m optbench.readme

test-ci:  ## correctness tests that need no downloads (what CI runs)
	$(PY) -m pytest -q -m "not data"

bench-baseline:  ## M1: FP32 eager latency/throughput (~6 min)
	$(PY) -m optbench.bench

accuracy:  ## M2: FP32 accuracy on the fixed eval sets (~2 min)
	$(PY) -m optbench.accuracy

quant:  ## M3: INT8 quantization table and kernel ISA check (~16 min)
	$(PY) -m optbench.m3
	$(PY) -m optbench.isa_check

compile:  ## M4: torch.compile vs eager, profile, fusion report (~20 min)
	$(PY) -m optbench.m4

fused:  ## M5: fused add+LayerNorm C++ operator benchmark (~5 min)
	$(PY) -m optbench.m5

bench: env bench-baseline accuracy quant compile fused  ## regenerate every results table (~50 min)
	@echo "All tables regenerated in results/ (machine record: docs/environment.md)"
