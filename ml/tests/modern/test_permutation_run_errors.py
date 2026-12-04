"""A fit that fails inside a permutation run names the permutation, never a data value."""

import pytest

from fbgc_ml.cv import nested
from fbgc_ml.cv.nested import FoldError
from fbgc_ml.glm.fit import GlmError
from fbgc_ml.modern.permutation_run import permutation_test


def test_a_failed_fit_names_the_permutation_and_keeps_the_fold(
    planted, small_logit, monkeypatch: pytest.MonkeyPatch
) -> None:
    x, y = planted
    calls = []

    def failing_fit(task: nested.OuterTask):
        calls.append(task)
        raise GlmError("fitted probabilities numerically 0 or 1 occurred")

    monkeypatch.setattr(nested, "fit_outer_fold", failing_fit)
    observed = {"roc_auc": 0.7, "balanced_accuracy": 0.7}
    with pytest.raises(FoldError) as caught:
        permutation_test(small_logit, x, y, observed, (3, 3, 3), jobs=1)
    fold = f"{small_logit.name}: repeat 0, outer fold 0"
    # the first permutation fails first; the message carries only names and indices
    assert str(caught.value) == (
        f"permutation 0: {fold}: GlmError: fitted probabilities numerically 0 or 1 occurred"
    )
    assert isinstance(caught.value.__cause__, FoldError) and len(calls) == 1
