"""tools/r_tidy_inputs.py: the tidy R inputs are the synthetic deck, S-IDs only, in S-ID order."""

import re
from pathlib import Path

import pandas as pd
import pytest
from r_tidy_inputs import FILES, REPO, main, write_inputs

from fbgc_ml.data.analysis import load_synthetic

SID = re.compile(r"S\d{3}")


@pytest.fixture(scope="module")
def inputs(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("tidy-inputs")
    write_inputs(out, load_synthetic(REPO / "data" / "synthetic"))
    return out


def read(folder: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(folder / name, dtype={"pid": str}, keep_default_na=False)


def test_the_four_files_are_written(inputs: Path) -> None:
    assert sorted(p.name for p in inputs.iterdir()) == sorted(FILES)


def test_people_are_s_ids_in_order(inputs: Path) -> None:
    people = read(inputs, "people.csv")
    assert list(people.columns) == ["pid", "gender"]
    assert people["pid"].str.fullmatch(SID).all()
    assert people["pid"].tolist() == sorted(people["pid"])


def test_features_keep_catalogue_order_and_write_missing_as_na(inputs: Path) -> None:
    features = pd.read_csv(inputs / "features.csv", dtype={"pid": str})
    data = load_synthetic(REPO / "data" / "synthetic")
    assert list(features.columns) == ["pid", *data.features.columns]
    assert features["pid"].tolist() == read(inputs, "people.csv")["pid"].tolist()
    text = (inputs / "features.csv").read_text(encoding="utf-8")
    assert ",NA" in text and ",," not in text


def test_the_catalogue_maps_2019_names(inputs: Path) -> None:
    catalogue = read(inputs, "catalogue.csv")
    mapped = dict(zip(catalogue["legacy_name"], catalogue["key"], strict=True))
    assert mapped["msg_MFprops.femmine"] == "msg_contacts_female_share"
    assert (catalogue["legacy_name"] == "").any()  # survey keys have no 2019 name


def test_folds_cover_the_training_rows_once(inputs: Path) -> None:
    folds = read(inputs, "folds.csv")
    labelled = read(inputs, "people.csv").query("gender in ['M', 'F']")
    assert len(folds) == len(labelled) - 70
    assert folds["pid"].is_unique and set(folds["pid"]) <= set(labelled["pid"])
    assert sorted(folds["fold"].unique()) == list(range(10))


def test_the_inputs_are_never_written_into_the_repo() -> None:
    assert main([str(REPO / "tmp-inputs")]) == 2
    assert not (REPO / "tmp-inputs").exists()
