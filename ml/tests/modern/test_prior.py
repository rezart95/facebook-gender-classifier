"""The prior shift: back from balanced weights to the prevalence scale."""

import numpy as np
import pytest
from scipy.special import logit

from fbgc_ml.models.prior import clip_probability, prior_shift


def test_the_prior_shift_adds_the_logit_of_the_prevalence() -> None:
    p = np.array([0.2, 0.5, 0.9])
    shifted = prior_shift(p, 0.25)
    assert np.allclose(logit(shifted), logit(p) + logit(0.25))
    assert np.all(np.diff(shifted) > 0)
    assert prior_shift(np.array([0.5]), 0.5)[0] == pytest.approx(0.5)
    with pytest.raises(ValueError, match="strictly between"):
        prior_shift(p, 0.0)


def test_probabilities_are_clipped_away_from_0_and_1() -> None:
    clipped = clip_probability(np.array([0.0, 0.3, 1.0]))
    assert 0.0 < clipped[0] < 1e-14 and clipped[1] == 0.3 and 1.0 - 1e-14 < clipped[2] < 1.0
