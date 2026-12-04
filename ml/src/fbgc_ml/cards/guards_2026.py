"""Rows 2b writes only when something went wrong, and the source-gated template blocks.

`<metric>.n_finite`: written when some repetition was non-finite. The card states how many
repetitions were undefined instead of a mean over the rest (undefined.py).
`glm_errors`: bootstrap resamples whose fit failed, shown beside "reproduced N of B". A run
from before 2b wrote it has none: counted as 0 in a synthetic render, refused in a private one.
Shares of training rows: a share times `model.n_used` is a count of people, which may be a small
cell, so such a share is shown only as yes or no (the `yesno` format: above zero or not).
`<!-- synthetic-only -->` blocks: kept in a synthetic render, dropped in any other; a block
that is nested or not closed, or a stray marker, is refused in every render.
"""

from __future__ import annotations

import re

from fbgc_ml.cards.placeholders import CardError
from fbgc_ml.cards.render import Resolved

GLM_ERRORS = "glm_errors"
SHARE_OF_ROWS = frozenset({"separation.share_fitted_extreme"})
YES_NO_NOTE = " (shown only as whether it is above zero)"
MARKER = "synthetic-only"
BLOCK = re.compile(r"<!-- synthetic-only -->\n(.*?)<!-- /synthetic-only -->\n\n?", re.DOTALL)


def check_share_shown_as_flag(name: str, fmt: str | None) -> str:
    """The note suffix for a share of training rows, which is shown only as yes or no."""
    if name not in SHARE_OF_ROWS:
        return ""
    if fmt != "yesno":
        raise CardError(f"`{name}` times the rows used is a count: shown only as yes or no")
    return YES_NO_NOTE


def absent_glm_errors(source: str, run_id: str) -> Resolved:
    if source != "synthetic":
        raise CardError(f"run {run_id} has no `{GLM_ERRORS}` row: not rendered as 0 for {source}")
    return Resolved("0", f"run `{run_id}` has no `{GLM_ERRORS}` row (counted as 0, synthetic only)")


def _block(match: re.Match[str], source: str) -> str:
    body = match.group(1)
    if MARKER in body:
        raise CardError("a synthetic-only block is nested or not closed in a template")
    return body + "\n" if source == "synthetic" else ""


def for_source(text: str, source: str) -> str:
    """Keep the synthetic-only blocks of a template in a synthetic render, drop them otherwise."""
    kept = BLOCK.sub(lambda match: _block(match, source), text)
    if MARKER in kept:
        raise CardError("a synthetic-only block is not closed in a template")
    if "<!--" in kept:  # e.g. a marker in other letter case: hidden text must never ship
        raise CardError("a template holds an HTML comment other than a synthetic-only block")
    return kept
