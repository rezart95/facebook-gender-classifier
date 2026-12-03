"""Publishing 2026 results: the new tables, run kind, catalogue keys, one row per (pid, repeat)."""

from pathlib import Path

import pandas as pd
import pytest
import sqlalchemy as sa

from fbgc_core.catalogue import default_catalogue
from fbgc_core.db.migrate import upgrade_to_head
from fbgc_ml.publish.checks import table_problems
from fbgc_ml.publish.publish import PublishError, publish_runs
from fbgc_ml.results.folder import RunResults, new_run
from fbgc_pipeline.load.database_load import load_database
from fbgc_pipeline.load.sources import synthetic_bundle

REPO = Path(__file__).resolve().parents[3]
KEY = default_catalogue().keys()[0]


def nested(era: str = "2026", key: str = KEY, repeats: tuple[int, int] = (0, 1)) -> RunResults:
    run = new_run(
        era=era,
        kind="nested_cv",
        model_type="logit_enet",
        source="synthetic",
        params={"feature_set": "all"},
        data_hash="d",
        seed=2026,
        commit="c",
    )
    tables = {
        "metrics": pd.DataFrame(
            {"metric": ["roc_auc", "roc_auc"], "repeat": [0, None], "fold": [1, None], "value": 0.6}
        ),
        "predictions": pd.DataFrame(
            {"pid": ["S001", "S001"], "repeat": list(repeats), "fold": [1, 2], "probability": 0.4}
        ),
        "calibration": pd.DataFrame(
            {"bin": [0, 1], "mean_predicted": [0.1, 0.3], "observed": [0.0, 0.5], "n": [5, 5]}
        ),
        "importance": pd.DataFrame(
            {"feature_key": [key], "measure": ["shap_mean_abs"], "value": [0.2], "lo": [0.1]}
        ).assign(hi=0.3),
        "permutation": pd.DataFrame({"permutation": [0, 1], "metric": "roc_auc", "value": 0.5}),
    }
    return RunResults(run, tables)


def test_unknown_keys_and_repeated_predictions_are_problems() -> None:
    assert table_problems(nested()) == []
    assert table_problems(nested(era="2019", key="msg_MFprops.femmine")) == []
    assert table_problems(nested(key="not_a_key"))[0].endswith(
        "1 importance feature keys are not catalogue keys"
    )
    assert table_problems(nested(repeats=(1, 1)))[0].endswith(
        "1 predictions repeat a (pid, repeat)"
    )


def test_the_new_tables_publish_twice_with_the_same_rows(tmp_path: Path) -> None:
    url = f"sqlite:///{(tmp_path / 'fbgc.sqlite').as_posix()}"
    upgrade_to_head(url)
    bundle = synthetic_bundle(REPO / "data" / "synthetic", REPO / "data" / "demo")
    load_database(url, bundle, default_catalogue())
    tables = ("calibration_bins", "feature_importance", "permutation_scores", "predictions")
    for _ in range(2):
        publish_runs(url, [nested()])
        with sa.create_engine(url).connect() as connection:
            counts = [
                connection.execute(sa.text(f"select count(*) from {t}")).scalar_one()
                for t in tables
            ]
            kind = connection.execute(sa.text("select kind from model_runs")).scalar_one()
        assert counts == [2, 1, 2, 2] and kind == "nested_cv"


def test_a_bad_table_stops_the_publish(tmp_path: Path) -> None:
    with pytest.raises(PublishError, match="not catalogue keys"):
        publish_runs(f"sqlite:///{(tmp_path / 'x.sqlite').as_posix()}", [nested(key="nope")])
