"""The odds ratio of a logit coefficient, exp(estimate), without numpy's overflow RuntimeWarning.

An estimate above about 709 overflows: the odds ratio is then inf, which the response schemas
serve as null (like NaN), with no warning on stderr and nothing for `-W error` to trip on.
"""

from __future__ import annotations

import math


def odds_ratio(estimate: float) -> float:
    try:
        return math.exp(estimate)
    except OverflowError:
        return math.inf
