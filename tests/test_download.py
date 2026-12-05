"""The downloader must accept only files whose size and SHA-256 match."""

import hashlib

import pytest

from optbench.download import ChecksumError, fetch, is_valid, sha256_of
from optbench.manifest import Asset

PAYLOAD = b"hello quantization\n" * 1000


def _asset(src, payload=PAYLOAD, **over):
    fields = dict(dest="sub/file.bin", url=src.as_uri(),
                  sha256=hashlib.sha256(payload).hexdigest(), size=len(payload))
    fields.update(over)
    return Asset(**fields)


def test_sha256_of_matches_hashlib(tmp_path):
    f = tmp_path / "x"
    f.write_bytes(PAYLOAD)
    assert sha256_of(f) == hashlib.sha256(PAYLOAD).hexdigest()


def test_fetch_downloads_verifies_and_caches(tmp_path):
    src = tmp_path / "src.bin"
    src.write_bytes(PAYLOAD)
    asset = _asset(src)
    out = fetch(asset, root=tmp_path / "art")
    assert out.read_bytes() == PAYLOAD
    assert is_valid(out, asset)
    # Second call must not re-download: remove the source and fetch again.
    src.unlink()
    assert fetch(asset, root=tmp_path / "art") == out


def test_fetch_rejects_wrong_checksum_and_leaves_nothing(tmp_path):
    src = tmp_path / "src.bin"
    src.write_bytes(PAYLOAD)
    asset = _asset(src, sha256="0" * 64)
    with pytest.raises(ChecksumError, match="sha256"):
        fetch(asset, root=tmp_path / "art")
    assert not list((tmp_path / "art").rglob("*.bin*"))


def test_fetch_rejects_wrong_size(tmp_path):
    src = tmp_path / "src.bin"
    src.write_bytes(PAYLOAD)
    with pytest.raises(ChecksumError, match="bytes"):
        fetch(_asset(src, size=len(PAYLOAD) + 1), root=tmp_path / "art")


def test_corrupted_cached_file_is_not_valid(tmp_path):
    src = tmp_path / "src.bin"
    src.write_bytes(PAYLOAD)
    asset = _asset(src)
    out = fetch(asset, root=tmp_path / "art")
    out.write_bytes(PAYLOAD[:-1] + b"X")  # same size, one byte flipped
    assert not is_valid(out, asset)
