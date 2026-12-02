"""The analysis frame from the synthetic deck and from (invented) anonymized tables."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fbgc_ml.data.analysis import AnalysisDataError, load_private, load_synthetic

REPO = Path(__file__).resolve().parents[2]
P1, P2 = "P" + "001", "P" + "002"


def write_private(folder: Path, pids: list[str]) -> None:
    folder.mkdir(parents=True)
    pd.DataFrame(
        {
            "pid": pids,
            "wave": [1, 2],
            "gender": ["M", "F"],
            "age_band": ["all", "all"],
            "relationship": ["unknown", "single"],
            "has_messages": [True, False],
            "has_survey": [True, True],
        }
    ).to_parquet(folder / "participants.parquet", index=False)
    pd.DataFrame(
        {
            "pid": [pids[0], pids[0], pids[1]],
            "feature_key": ["msg_count", "self_esteem", "self_esteem"],
            "value": [12.0, 3.1, 2.4],
        }
    ).to_parquet(folder / "features_long.parquet", index=False)


def test_the_synthetic_deck_loads_in_catalogue_order() -> None:
    data = load_synthetic(REPO / "data" / "synthetic")
    assert data.source == "synthetic"
    assert data.features.index.tolist() == data.participants["pid"].tolist()
    keys = data.catalogue.keys()
    order = [k for k in keys if k in data.features.columns]
    assert data.features.columns.tolist() == order
    assert set(data.features.dtypes.astype(str)) == {"float64"}
    assert set(data.label().dropna().unique()) == {0.0, 1.0}


def test_private_tables_pivot_to_a_wide_frame(tmp_path: Path) -> None:
    write_private(tmp_path / "anonymized", [P2, P1])
    data = load_private(tmp_path / "anonymized")
    assert data.participants["pid"].tolist() == [P1, P2]
    assert data.features.columns.tolist() == ["msg_count", "self_esteem"]
    assert data.features.loc[P1, "self_esteem"] == 2.4
    assert np.isnan(data.features.loc[P1, "msg_count"])
    assert data.frame()["y"].tolist() == [0.0, 1.0]  # P1 is F, P2 is M


def test_synthetic_ids_in_the_private_folder_are_refused(tmp_path: Path) -> None:
    write_private(tmp_path / "anonymized", ["S001", "S002"])
    with pytest.raises(AnalysisDataError, match="not private P-IDs"):
        load_private(tmp_path / "anonymized")
