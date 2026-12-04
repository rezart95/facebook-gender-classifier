"""A SQLite database seeded like the CI one, plus a small made-up nested-CV run (2 repeats).

The synthetic bundle is loaded, every committed results folder under data/results is published,
and one `nested_cv` run is published whose thresholds are 2a's confusion counts summed over the
repeats, so the threshold parity test also covers repeated CV. Built once per test session.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import sqlalchemy as sa

from fbgc_api.settings import ApiSettings
from fbgc_api.snapshot.build import build_snapshot
from fbgc_api.snapshot.model import Snapshot
from fbgc_api.snapshot.tables import read_tables
from fbgc_core.catalogue import default_catalogue
from fbgc_core.db.migrate import upgrade_to_head
from fbgc_ml.publish.publish import publish_runs
from fbgc_ml.replication.scoring import THRESHOLDS, confusion
from fbgc_ml.results.folder import RunResults, new_run, read_results, run_folders
from fbgc_ml.results.identity import run_id
from fbgc_pipeline.load.database_load import load_database
from fbgc_pipeline.load.sources import synthetic_bundle

REPO = Path(__file__).resolve().parents[2]
REPEATS = 2
FOLDS = 5
NESTED_PARAMS = {"model": "logit_enet", "repetitions": REPEATS, "purpose": "api tests"}
NESTED_HASH = "api-test-fixture"


def nested_tables(label: pd.Series) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(2026)
    pids = list(label.index)
    parts = []
    for repeat in range(REPEATS):
        parts.append(
            pd.DataFrame(
                {
                    "pid": pids,
                    "repeat": repeat,
                    "fold": rng.permutation(len(pids)) % FOLDS,
                    "probability": rng.random(len(pids)),
                }
            )
        )
    predictions = pd.concat(parts, ignore_index=True)
    rows = []
    for threshold in THRESHOLDS:
        counts = [
            confusion(label.loc[part["pid"]].set_axis(part.index), part["probability"], threshold)
            for part in parts
        ]
        rows.append({"threshold": float(threshold), **pd.DataFrame(counts).sum().to_dict()})
    nan = float("nan")
    return {
        "predictions": predictions,
        "thresholds": pd.DataFrame(rows),
        "metrics": pd.DataFrame(
            {
                "metric": ["test.roc_auc"] * 3 + ["param.C"],
                "repeat": [None, 0, 1, 0],
                "fold": [None, None, None, 2],
                "value": [0.61, 0.6, 0.62, 0.1],
            }
        ),
        "calibration": pd.DataFrame(
            {"bin": [0, 1], "mean_predicted": [0.1, 0.3], "observed": [0.12, 0.28], "n": [70, 70]}
        ),
        "importance": pd.DataFrame(
            {
                "feature_key": ["msg_count", "msg_count"],
                "measure": ["shap_mean_abs", "nonzero_share"],
                "value": [0.2, 0.9],
                "lo": [0.1, nan],
                "hi": [0.3, nan],
            }
        ),
        "permutation": pd.DataFrame(
            {"permutation": [0, 1], "metric": ["roc_auc", "roc_auc"], "value": [0.5, 0.48]}
        ),
    }


def nested_run(label: pd.Series) -> RunResults:
    run = new_run(
        era="2026",
        kind="nested_cv",
        model_type="logit_enet",
        source="synthetic",
        params=NESTED_PARAMS,
        data_hash=NESTED_HASH,
        seed=2026,
        commit="test",
        cv_scheme=f"test fixture {REPEATS}x{FOLDS}",
    )
    return RunResults(run, nested_tables(label))


def labelled(url: str) -> pd.Series:
    engine = sa.create_engine(url)
    try:
        with engine.connect() as connection:
            rows = connection.execute(sa.text("SELECT pid, gender FROM participants")).all()
    finally:
        engine.dispose()
    gender = pd.Series({pid: g for pid, g in rows}).sort_index()
    return gender.map({"M": 1.0, "F": 0.0}).dropna()


@pytest.fixture(scope="session")
def seeded_url(tmp_path_factory: pytest.TempPathFactory) -> str:
    url = f"sqlite:///{(tmp_path_factory.mktemp('db') / 'fbgc.sqlite').as_posix()}"
    upgrade_to_head(url)
    bundle = synthetic_bundle(REPO / "data" / "synthetic", REPO / "data" / "demo")
    load_database(url, bundle, default_catalogue())
    committed = [read_results(folder) for folder in run_folders(REPO / "data" / "results")]
    publish_runs(url, [*committed, nested_run(labelled(url))])
    return url


@pytest.fixture(scope="session")
def nested_run_id() -> str:
    return run_id("2026", "nested_cv", "synthetic", NESTED_PARAMS, NESTED_HASH)


@pytest.fixture(scope="session")
def snapshot(seeded_url: str) -> Snapshot:
    engine = sa.create_engine(seeded_url)
    with engine.connect() as connection:
        frames = read_tables(connection)
    engine.dispose()
    return build_snapshot(frames, "synthetic", datetime.now(UTC))


@pytest.fixture(scope="session")
def api_settings(seeded_url: str) -> ApiSettings:
    return ApiSettings(
        database_url=seeded_url,
        require_readonly=False,
        compute_workers=1,
        rate_limits_enabled=False,
        allowed_origins="https://example.org",
    )
