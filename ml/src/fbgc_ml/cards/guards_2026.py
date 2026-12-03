"""Rows 2b writes only when something went wrong; the card fails closed on both.

`<metric>.n_finite`: written when some repetition was non-finite, so the mean is over a subset.
The card refuses to cite such a metric rather than average a subset in silence.
`glm_errors`: bootstrap resamples whose fit failed, shown beside "reproduced N of B". A run
from before 2b wrote it has none: counted as 0 in a synthetic render, refused in a private one.
"""

from __future__ import annotations

import re

from fbgc_ml.cards.placeholders import CardError
from fbgc_ml.cards.render import Resolved

GLM_ERRORS = "glm_errors"
BLOCK = re.compile(r"<!-- synthetic-only -->\n(.*?)<!-- /synthetic-only -->\n\n?", re.DOTALL)


def check_all_finite(run_id: str, name: str, metrics: dict[str, float]) -> None:
    """Refuse `name` when its metric (itself or the part before the last dot) has n_finite."""
    for stem in dict.fromkeys((name, name.rpartition(".")[0])):
        if stem and f"{stem}.n_finite" in metrics:
            raise CardError(
                f"run {run_id} has `{stem}.n_finite`: some repetition of `{stem}` was not finite, "
                f"so the card will not average the rest ({name!r})"
            )


def absent_glm_errors(source: str, run_id: str) -> Resolved:
    if source != "synthetic":
        raise CardError(f"run {run_id} has no `{GLM_ERRORS}` row: not rendered as 0 for {source}")
    return Resolved("0", f"run `{run_id}` has no `{GLM_ERRORS}` row (counted as 0, synthetic only)")


def for_source(text: str, source: str) -> str:
    """Keep the synthetic-only blocks of a template in a synthetic render, drop them otherwise."""
    kept = BLOCK.sub(lambda m: m.group(1) + "\n" if source == "synthetic" else "", text)
    if "synthetic-only" in kept:
        raise CardError("a synthetic-only block is not closed in a template")
    return kept
