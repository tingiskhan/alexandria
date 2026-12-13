import os
from pathlib import Path

from alexandria_mcp.page_images import OriginalCache


def test_cache_round_trip_and_keys_per_version(tmp_path: Path) -> None:
    cache = OriginalCache(tmp_path, 100)
    old, new = OriginalCache.key("/a.pdf", "h1"), OriginalCache.key("/a.pdf", "h2")

    assert cache.get(old) is None
    cache.put(old, b"version 1")

    assert cache.get(old) == b"version 1"
    assert old != new
    assert cache.get(new) is None


def test_cache_evicts_the_least_recently_used_first(tmp_path: Path) -> None:
    cache = OriginalCache(tmp_path, 25)
    cache.put("a", b"a" * 10)
    cache.put("b", b"b" * 10)
    os.utime(tmp_path / "a", (1, 1))
    os.utime(tmp_path / "b", (2, 2))
    assert cache.get("a") is not None  # a use: a is now the most recent

    cache.put("c", b"c" * 10)

    assert cache.get("b") is None
    assert cache.get("a") == b"a" * 10
    assert cache.get("c") == b"c" * 10
    assert cache.size() <= 25


def test_cache_skips_content_larger_than_itself(tmp_path: Path) -> None:
    cache = OriginalCache(tmp_path, 5)
    cache.put("big", b"x" * 6)

    assert cache.get("big") is None
    assert cache.size() == 0


def test_a_zero_byte_cache_is_off(tmp_path: Path) -> None:
    cache = OriginalCache(tmp_path / "never-created", 0)
    cache.put("a", b"a")

    assert cache.get("a") is None
    assert not (tmp_path / "never-created").exists()


def test_cache_ignores_files_being_written(tmp_path: Path) -> None:
    cache = OriginalCache(tmp_path, 10)
    (tmp_path / ".tmp-partial").write_bytes(b"x" * 100)
    cache.put("a", b"a" * 5)

    assert cache.size() == 5
    assert (tmp_path / ".tmp-partial").exists()
