"""The publish gate: private runs stay local and off libpq redirects; checks precede any write."""

from pathlib import Path

import pandas as pd
import pytest
import sqlalchemy as sa

from fbgc_core.catalogue import default_catalogue
from fbgc_core.db.migrate import upgrade_to_head
from fbgc_core.db.models import Participant
from fbgc_ml.publish.publish import PublishError, publish_runs
from fbgc_ml.results.folder import RunResults, new_run
from fbgc_pipeline.load.database_load import load_database
from fbgc_pipeline.load.sources import synthetic_bundle

REPO = Path(__file__).resolve().parents[2]
PRIVATE_PID = "P" + "001"
PASSWORD = "hunter2-secret"


def results(source: str, pids: list[str], seed: int = 50) -> RunResults:
    run = new_run(
        era="2026",
        kind="replication",
        model_type="stepwise_logit",
        source=source,
        params={"seed": seed},
        data_hash="d",
        seed=seed,
        commit="abc",
    )
    return RunResults(
        run,
        {
            "predictions": pd.DataFrame(
                {"pid": pids, "fold": [None] * len(pids), "probability": 0.3}
            ),
            "split_2019": pd.DataFrame({"pid": pids, "split": ["test"] * len(pids)}),
        },
    )


def database(tmp_path: Path, extra_pids: tuple[str, ...] = ()) -> str:
    url = f"sqlite:///{(tmp_path / 'fbgc.sqlite').as_posix()}"
    upgrade_to_head(url)
    bundle = synthetic_bundle(REPO / "data" / "synthetic", REPO / "data" / "demo")
    load_database(url, bundle, default_catalogue())
    engine = sa.create_engine(url)
    with engine.begin() as connection:
        for pid in extra_pids:
            row = {"wave": 1, "gender": "F", "age_band": "18-24", "relationship": "single"}
            connection.execute(
                sa.insert(Participant),
                [{"pid": pid, **row, "has_messages": True, "has_survey": True}],
            )
    engine.dispose()
    return url


def run_count(url: str) -> int:
    with sa.create_engine(url).connect() as connection:
        return connection.execute(sa.text("select count(*) from model_runs")).scalar_one()


@pytest.mark.parametrize("variable", ["PGHOSTADDR", "PGSERVICE"])
def test_a_private_run_is_refused_while_a_libpq_redirect_is_set(
    monkeypatch: pytest.MonkeyPatch, variable: str
) -> None:
    monkeypatch.setenv(variable, "somewhere")
    url = f"postgresql+psycopg://u:{PASSWORD}@localhost:5432/fbgc"
    with pytest.raises(PublishError) as refused:
        publish_runs(url, [results("private", [PRIVATE_PID])])
    assert PRIVATE_PID not in str(refused.value)
    assert PASSWORD not in str(refused.value)


def test_a_private_run_is_refused_for_a_sqlite_file_inside_the_repo() -> None:
    inside = REPO / "data" / "never-created.sqlite"
    with pytest.raises(PublishError) as refused:
        publish_runs(f"sqlite:///{inside.as_posix()}", [results("private", [PRIVATE_PID])])
    assert PRIVATE_PID not in str(refused.value)
    assert not inside.exists()


def test_a_private_run_publishes_to_a_local_sqlite_file(tmp_path: Path) -> None:
    url = database(tmp_path, (PRIVATE_PID,))
    summary = publish_runs(url, [results("private", [PRIVATE_PID])])
    assert next(iter(summary.values()))["predictions"] == 1
    assert run_count(url) == 1


def test_nothing_is_written_when_a_later_run_has_an_unloaded_participant(tmp_path: Path) -> None:
    url = database(tmp_path)
    runs = [results("synthetic", ["S001"], seed=1), results("synthetic", ["S999"], seed=2)]
    with pytest.raises(PublishError, match="participants are not loaded") as refused:
        publish_runs(url, runs)
    assert "S999" not in str(refused.value)
    assert run_count(url) == 0
