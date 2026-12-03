"""Start-up guards (spec §8): the app refuses to start rather than serve the wrong data.

- every pid matches one pattern, S-IDs or P-IDs (a mix fails); that sets the snapshot source,
  and every `model_runs.source` must agree;
- the source must be the one FBGC_API_DATA_SOURCE expects;
- a private snapshot only from a local database, with no libpq redirect variable (the 1b/2a
  rule; Part 4 replaces it with the launch-gate flag, on the owner's word only), and served to
  local clients only: no FBGC_API_TRUST_CLOUDFLARE and no allowed origin other than localhost,
  127.0.0.1 or [::1] (the request side is `guards/local_clients.py`);
- every trace has exactly the six stages `record_trace` writes, which records fake profiles only
  (`fbgc load` refuses a trace not marked fake; the flag itself is not stored), and every trace's
  `profile_label` starts with `fake-`, so a real trace row is never served.
Messages carry counts, never ids or the URL.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from urllib.parse import urlsplit

import pandas as pd
from sqlalchemy import make_url
from sqlalchemy.exc import ArgumentError

from fbgc_api.snapshot.errors import SnapshotError
from fbgc_pipeline.load.database_load import is_local_database
from fbgc_pipeline.load.local_db import LIBPQ_REDIRECTS
from fbgc_pipeline.load.sources import PRIVATE_ID, SYNTHETIC_ID

PATTERNS = {"synthetic": SYNTHETIC_ID, "private": PRIVATE_ID}
FAKE_LABEL = "fake-"
LOCAL_ORIGIN_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
TRACE_STAGES = (
    "raw_html",
    "parsed_messages",
    "owner_split",
    "dictionary_hits",
    "features",
    "anonymized",
)


def detect_source(pids: pd.Series) -> str:
    if pids.empty:
        raise SnapshotError("the database holds no participants")
    text = pids.astype(str)
    for source, pattern in PATTERNS.items():
        if text.str.fullmatch(pattern).all():
            return source
    counts = {source: int(text.str.fullmatch(p).sum()) for source, p in PATTERNS.items()}
    raise SnapshotError(
        f"participant ids are mixed or unknown: {counts['synthetic']} S-IDs, "
        f"{counts['private']} P-IDs, {len(text) - sum(counts.values())} other"
    )


def check_runs_source(runs: pd.DataFrame, source: str) -> None:
    other = int((runs["source"].astype(str) != source).sum())
    if other:
        raise SnapshotError(f"{other} model runs are not {source} like the participants")


def check_expected_source(source: str, expected: str) -> None:
    if source != expected:
        raise SnapshotError(
            f"the database holds {source} data but FBGC_API_DATA_SOURCE is {expected}"
        )


def check_private_destination(url: str, environ: Mapping[str, str] = os.environ) -> None:
    try:
        parsed = make_url(url)
    except (ArgumentError, ValueError):
        raise SnapshotError("the database URL is not valid") from None
    if not is_local_database(parsed) or LIBPQ_REDIRECTS & environ.keys():
        raise SnapshotError("private data is served only from a local database before launch")


def is_local_origin(origin: str) -> bool:
    try:
        parts = urlsplit(origin)
        return parts.scheme in ("http", "https") and parts.hostname in LOCAL_ORIGIN_HOSTS
    except ValueError:
        return False


def check_private_clients(trust_cloudflare: bool, origins: Sequence[str]) -> None:
    if trust_cloudflare:
        raise SnapshotError(
            "private data is not served through Cloudflare before launch "
            "(FBGC_API_TRUST_CLOUDFLARE is true)"
        )
    foreign = sum(not is_local_origin(origin) for origin in origins)
    if foreign:
        raise SnapshotError(
            f"private data is served to local clients only before launch: {foreign} "
            "allowed origins are not local"
        )


def check_traces(traces: pd.DataFrame) -> None:
    wrong = 0
    for stages in traces["stages"]:
        names = [stage.get("stage") for stage in stages] if isinstance(stages, list) else None
        wrong += names != list(TRACE_STAGES)
    if wrong:
        raise SnapshotError(f"{wrong} traces do not have the fake-profile trace stages")
    unlabelled = sum(
        not (isinstance(label, str) and label.startswith(FAKE_LABEL))
        for label in traces["profile_label"]
    )
    if unlabelled:
        raise SnapshotError(f"{unlabelled} traces are not labelled as fake profiles")
