"""Deterministic run ids: `<era>-<kind>-<source>-<first 8 hex of SHA-256(params + fingerprint)>`.

The fingerprint is the SHA-256 of the analysis frame written as canonical CSV (17 significant
digits, LF line ends), so the same data and parameters always give the same run id and a
rerun replaces the same rows.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping

import pandas as pd


def fingerprint(frame: pd.DataFrame) -> str:
    text = frame.to_csv(index=True, lineterminator="\n", float_format="%.17g")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_params(params: Mapping[str, object]) -> str:
    return json.dumps(params, sort_keys=True, separators=(",", ":"), default=str)


def run_id(era: str, kind: str, source: str, params: Mapping[str, object], data_hash: str) -> str:
    digest = hashlib.sha256((canonical_params(params) + data_hash).encode("utf-8")).hexdigest()
    return f"{era}-{kind}-{source}-{digest[:8]}"
