"""Download every asset in the manifest and verify its SHA-256.

Usage: ``python -m optbench.download``

A file that is already present with the right checksum is skipped. A download
is written to a ``.part`` file and only renamed into place after its checksum
matches, so an interrupted or corrupted download never looks valid.
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

from optbench.manifest import ASSETS, Asset
from optbench.paths import ARTIFACTS

_CHUNK = 1 << 20  # 1 MiB


class ChecksumError(RuntimeError):
    pass


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def is_valid(path: Path, asset: Asset) -> bool:
    """True if ``path`` exists and has the asset's size and SHA-256."""
    return path.is_file() and path.stat().st_size == asset.size and sha256_of(path) == asset.sha256


def fetch(asset: Asset, root: Path = ARTIFACTS) -> Path:
    """Download ``asset`` under ``root`` unless a verified copy is already there."""
    dest = root / asset.dest
    if is_valid(dest, asset):
        print(f"ok (cached)  {asset.dest}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    print(f"downloading  {asset.dest}  ({asset.size / 1e6:.1f} MB)")
    with urllib.request.urlopen(asset.url, timeout=60) as resp, open(tmp, "wb") as out:
        while chunk := resp.read(_CHUNK):
            out.write(chunk)
    verify_or_raise(tmp, asset)
    tmp.replace(dest)
    print(f"ok (sha256)  {asset.dest}")
    return dest


def verify_or_raise(path: Path, asset: Asset) -> None:
    size = path.stat().st_size
    if size != asset.size:
        path.unlink()
        raise ChecksumError(f"{asset.dest}: expected {asset.size} bytes, got {size}")
    got = sha256_of(path)
    if got != asset.sha256:
        path.unlink()
        raise ChecksumError(f"{asset.dest}: expected sha256 {asset.sha256}, got {got}")


def main() -> int:
    for asset in ASSETS:
        fetch(asset)
    print(f"All {len(ASSETS)} assets verified in {ARTIFACTS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
