"""The pinned trio works together: pandas 3, scikit-learn 1.9.1 and LightGBM 4.7.0."""

import warnings

import lightgbm
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression


def test_the_pins_are_installed() -> None:
    assert sklearn.__version__ == "1.9.1"
    assert lightgbm.__version__ == "4.7.0"
    assert int(pd.__version__.split(".")[0]) >= 3


def test_saga_elastic_net_takes_l1_ratio_and_c_without_a_deprecation(planted) -> None:
    x, y = planted
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = LogisticRegression(
            solver="saga", C=1.0, l1_ratio=0.5, max_iter=5000, tol=1e-3, class_weight="balanced"
        ).fit(x.fillna(0.0), y)
    assert model.coef_.shape == (1, 6)


def test_lightgbm_fits_a_pandas_frame_with_missing_values_deterministically(planted) -> None:
    x, y = planted
    settings = {
        "n_estimators": 20,
        "num_leaves": 4,
        "deterministic": True,
        "force_row_wise": True,
        "n_jobs": 1,
        "random_state": 5,
        "verbose": -1,
        "colsample_bytree": 0.5,
    }
    first = lightgbm.LGBMClassifier(**settings).fit(x, y).predict_proba(x)[:, 1]
    again = lightgbm.LGBMClassifier(**settings).fit(x, y).predict_proba(x)[:, 1]
    assert np.array_equal(first, again)
    contributions = lightgbm.LGBMClassifier(**settings).fit(x, y).predict(x, pred_contrib=True)
    assert contributions.shape == (len(x), 7)
