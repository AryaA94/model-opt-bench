import os

# Run the M6 Triton kernel on CPU through Triton's interpreter. Must be set
# before anything imports triton (torch.compile can), so it lives here.
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest

from optbench.manifest import ASSETS
from optbench.paths import ARTIFACTS


def _have_artifacts() -> bool:
    return all((ARTIFACTS / a.dest).is_file() for a in ASSETS)


def pytest_collection_modifyitems(config, items):
    if _have_artifacts():
        return
    skip = pytest.mark.skip(reason="artifacts not downloaded (run `make download`)")
    for item in items:
        if "data" in item.keywords:
            item.add_marker(skip)
