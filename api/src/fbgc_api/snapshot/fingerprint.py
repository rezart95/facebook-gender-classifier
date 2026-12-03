"""SHA-256 over the sorted contents of every table read: the ETag and `/v1/meta` fingerprint.

Each row is written as canonical JSON (sorted keys, floats by repr), rows are sorted, and the
table name precedes its rows, so the same database always gives the same fingerprint.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping

import pandas as pd


def canonical_rows(frame: pd.DataFrame) -> list[str]:
    records = frame.astype(object).where(frame.notna(), None).to_dict("records")
    return sorted(json.dumps(row, sort_keys=True, default=str) for row in records)


def fingerprint(frames: Mapping[str, pd.DataFrame]) -> str:
    digest = hashlib.sha256()
    for name in sorted(frames):
        digest.update(f"\n#{name}\n".encode())
        for line in canonical_rows(frames[name]):
            digest.update(line.encode("utf-8"))
            digest.update(b"\n")
    return digest.hexdigest()
