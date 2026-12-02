"""Guards for loading real (pseudonymous) data: kept out of `fbgc_pipeline.cli`, whose import
registers the plugin commands, so that library modules can use them without a cycle."""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import URL

from fbgc_core.settings import find_repo_root, is_inside

LIBPQ_REDIRECTS = frozenset({"PGHOSTADDR", "PGSERVICE"})


def repo_root() -> Path:
    return find_repo_root(Path(__file__))


def sqlite_file_inside_repo(url: URL) -> bool:
    """A file-based SQLite database (plain path or `file:` URI) resolving inside the repository."""
    if url.get_backend_name() != "sqlite" or url.database in (None, "", ":memory:"):
        return False
    path = str(url.database).removeprefix("file:").split("?", 1)[0]  # sqlite file: URIs
    return is_inside(Path(path), repo_root())
