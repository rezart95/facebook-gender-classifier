"""Publishing results folders into SQLite: idempotent, id-checked, private only to local."""

from pathlib import Path

import pandas as pd
import pytest
import sqlalchemy as sa

from fbgc_core.catalogue import default_catalogue
from fbgc_core.db.migrate import upgrade_to_head
from fbgc_ml.publish.publish import PublishError, publish_runs
from fbgc_ml.results.folder import RunResults, new_run
from fbgc_pipeline.load.database_load import load_database
from fbgc_pipeline.load.sources import synthetic_bundle

REPO = Path(__file__).resolve().parents[2]
TABLES = ("model_runs", "model_metrics", "stepwise_trace", "predictions", "group_tests")


def database(tmp_path: Path) -> str:
    url = f"sqlite:///{(tmp_path / 'fbgc.sqlite').as_posix()}"
    upgrade_to_head(url)
    bundle = synthetic_bundle(REPO / "data" / "synthetic", REPO / "data" / "demo")
    load_database(url, bundle, default_catalogue())
    return url


def results(source: str = "synthetic", pid: str = "S001") -> RunResults:
    run = new_run(
        era="2026",
        kind="replication",
        model_type="stepwise_logit",
        source=source,
        params={"seed": 50},
        data_hash="d",
        seed=50,
        commit="abc",
    )
    nan = float("nan")
    return RunResults(
        run,
        {
            "metrics": pd.DataFrame(
                {"metric": ["a", "b"], "repeat": [None, 0], "fold": [None, 1], "value": [1.0, nan]}
            ),
            "stepwise": pd.DataFrame(
                {
                    "step": [0, 1],
                    "action": ["start", "+"],
                    "feature_key": [None, "msg_count"],
                    "aic": [300.0, 290.0],
                }
            ),
            "predictions": pd.DataFrame(
                {"pid": [pid], "repeat": [0], "fold": [None], "probability": [0.3]}
            ),
            "split_2019": pd.DataFrame({"pid": [pid, pid[0] + "002"], "split": ["test", "train"]}),
            "group_tests": pd.DataFrame(
                {
                    "feature_key": ["msg_count"],
                    "n_f": [3],
                    "n_m": [2],
                    "then_test": ["skipped"],
                    **{
                        c: [nan]
                        for c in (
                            "then_stat",
                            "then_p",
                            "g",
                            "g_lo",
                            "g_hi",
                            "rb",
                            "rb_lo",
                            "rb_hi",
                            "p_mw",
                            "p_holm",
                            "p_bh",
                            "p_holm_family",
                            "p_bh_family",
                        )
                    },
                }
            ),
        },
    )


def counts(url: str) -> dict[str, int]:
    with sa.create_engine(url).connect() as connection:
        return {
            t: connection.execute(sa.text(f"select count(*) from {t}")).scalar_one() for t in TABLES
        }


def test_publishing_twice_gives_the_same_rows(tmp_path: Path) -> None:
    url = database(tmp_path)
    first = publish_runs(url, [results()])
    once = counts(url)
    publish_runs(url, [results()])
    assert (
        counts(url)
        == once
        == {
            "model_runs": 1,
            "model_metrics": 1,  # the NaN metric is not stored
            "stepwise_trace": 2,
            "predictions": 1,
            "group_tests": 1,
        }
    )
    assert next(iter(first.values()))["split_2019"] == 2
    with sa.create_engine(url).connect() as connection:
        split = dict(
            connection.execute(
                sa.text("select pid, split_2019 from participants where split_2019 is not null")
            ).all()
        )
        metrics = connection.execute(sa.text("select metric from model_metrics")).scalars()
        assert list(metrics) == ["a"]
    assert split == {"S001": "test", "S002": "train"}


def test_a_synthetic_run_with_a_private_id_is_refused(tmp_path: Path) -> None:
    with pytest.raises(PublishError, match="2 participant ids are not S-IDs"):
        publish_runs(database(tmp_path), [results(pid="P" + "001")])


def test_a_private_run_goes_only_to_a_local_database() -> None:
    remote = "postgresql+psycopg://u:p@db.example.org:5432/fbgc"
    with pytest.raises(PublishError, match="local database"):
        publish_runs(remote, [results(source="private", pid="P" + "001")])


def test_participants_must_be_loaded_first(tmp_path: Path) -> None:
    url = database(tmp_path)
    with pytest.raises(PublishError, match="participants are not loaded"):
        publish_runs(url, [results(pid="S999")])
    assert counts(url)["model_runs"] == 0
