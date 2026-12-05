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
