import re

from optbench.manifest import ASSETS


def test_every_asset_is_pinned():
    for a in ASSETS:
        assert re.fullmatch(r"[0-9a-f]{64}", a.sha256), a.dest
        assert a.size > 0
        if "huggingface.co" in a.url:
            # Must point at a fixed 40-hex commit, never a moving branch like main.
            assert re.search(r"/resolve/[0-9a-f]{40}/", a.url), a.url


def test_destinations_are_unique():
    dests = [a.dest for a in ASSETS]
    assert len(dests) == len(set(dests))
