"""Tests for the per-run golem.md loader (hot reload by mtime).

The loader re-reads only when the file's modification time changed and serves a
cached snapshot otherwise. The cache is keyed by path, so each test's tmp_path
file is isolated. mtimes are set explicitly with ``os.utime`` rather than relying
on filesystem timestamp granularity, so both branches are exercised determinably.
"""

import os
from pathlib import Path

from golem.agent.prompts import resolve_golem_md


def test_absent_or_unset_path_yields_empty_string(tmp_path: Path) -> None:
    assert resolve_golem_md(None) == ""
    assert resolve_golem_md(tmp_path / "missing.md") == ""


def test_reads_then_serves_cache_until_mtime_changes(tmp_path: Path) -> None:
    path = tmp_path / "golem.md"
    path.write_text("version one")

    # First resolve reads and caches.
    assert resolve_golem_md(path) == "version one"
    original = path.stat()

    # Content changes but the mtime is reset to its prior value: the cache is
    # served, so the stale snapshot comes back (no re-read on an unchanged mtime).
    path.write_text("version two")
    os.utime(path, ns=(original.st_atime_ns, original.st_mtime_ns))
    assert resolve_golem_md(path) == "version one"

    # Bumping the mtime forward forces a re-read of the new content.
    os.utime(path, ns=(original.st_atime_ns, original.st_mtime_ns + 1_000_000_000))
    assert resolve_golem_md(path) == "version two"
