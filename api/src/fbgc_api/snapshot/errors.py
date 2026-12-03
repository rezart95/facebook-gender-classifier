"""The API refuses to start with a `SnapshotError`; its message holds counts, never ids."""

from __future__ import annotations


class SnapshotError(RuntimeError):
    """The database may not be served (wrong ids, wrong source, a writable role, ...)."""
