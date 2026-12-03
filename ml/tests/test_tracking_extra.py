"""MLflow is an optional extra (fbgc-ml[tracking]): without it, tracking fails with a hint."""

import sys

import pytest

from fbgc_ml.tracking.mlflow_log import TrackingError, quiet_mlflow


def test_missing_mlflow_names_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "mlflow", None)  # `import mlflow` now raises ImportError
    with pytest.raises(TrackingError, match=r"fbgc-ml\[tracking\]"):
        quiet_mlflow()
