"""Rebuilding the 2019 merged table from a fake bundle (invented RData files only)."""

import pandas as pd
import pyreadr
import pytest

from fbgc_ml.data.legacy_2019 import LegacyLayoutError, build_merged, load_legacy_2019
from fbgc_ml.replication.design import candidate_columns, numeric_columns, r_split
from fbgc_ml.rsample.sample import SampleKind
from fbgc_pipeline.validate.legacy_table import read_legacy_gender_rows


def test_the_merged_table_has_the_2019_shape(legacy_bundle) -> None:
    merged = load_legacy_2019(legacy_bundle.features, legacy_bundle.scales, legacy_bundle.info)
    assert merged.table.shape == (324, 528 + 62 - 24)
    assert merged.label.tolist() == legacy_bundle.labels
    assert merged.report["info_duplicate_dropped"] == "second"
    assert merged.report["feature_duplicate_dropped"] == "second"
    assert merged.report["scale_rows_matched"] == 300
    assert merged.report["scale_columns_dropped_2019"] == legacy_bundle.scale_columns[33:57]


def test_the_info_reader_returns_only_the_code_and_the_label(legacy_bundle) -> None:
    rows, width = read_legacy_gender_rows(legacy_bundle.info)
    assert rows.columns.tolist() == ["CODICE.ZIP", "sesso"]
    assert width == 9
    cells = [str(value) for value in rows.to_numpy().ravel()]
    assert not any("invented-" in value for value in cells)


def test_nothing_from_the_info_table_but_the_label_survives(legacy_bundle) -> None:
    merged = load_legacy_2019(legacy_bundle.features, legacy_bundle.scales, legacy_bundle.info)
    assert "msg_MFprops.maschi" not in merged.table.columns
    assert not any(c in merged.table.columns for c in ("nome", "email", "sesso", "CODICE.ZIP"))
    leaked = [str(value) for value in merged.report.values()] + merged.codes.astype(str).tolist()
    assert not any("invented-" in value for value in leaked)
    assert "invented-" not in repr(merged)  # codes and table stay out of the repr


def test_scales_join_by_first_match_and_codes_are_normalised(legacy_bundle) -> None:
    merged = load_legacy_2019(legacy_bundle.features, legacy_bundle.scales, legacy_bundle.info)
    assert merged.table.loc[5, "scale_01"] == 99.0  # the first of two rows for that code
    assert merged.table["scale_01"].isna().sum() == 24  # people without a scale row
    assert merged.codes.iloc[0] == "QZ" + "10000"


def test_a_position_without_a_duplicate_is_refused(legacy_bundle) -> None:
    features = next(iter(pyreadr.read_r(str(legacy_bundle.features)).values()))
    info = next(iter(pyreadr.read_r(str(legacy_bundle.info)).values()))[["CODICE.ZIP", "sesso"]]
    scales = next(iter(pyreadr.read_r(str(legacy_bundle.scales)).values()))
    with pytest.raises(LegacyLayoutError, match="row 2 is not a duplicated code"):
        build_merged(features, info, scales, 9, feature_row=2)
    with pytest.raises(LegacyLayoutError, match="10 columns"):
        build_merged(features, info, scales, 10)


def test_a_missing_label_is_refused(legacy_bundle) -> None:
    features = next(iter(pyreadr.read_r(str(legacy_bundle.features)).values()))
    info = next(iter(pyreadr.read_r(str(legacy_bundle.info)).values()))[["CODICE.ZIP", "sesso"]]
    info.loc[info["CODICE.ZIP"] == features["CODICE.ZIP"].iloc[0], "sesso"] = "?"
    scales = next(iter(pyreadr.read_r(str(legacy_bundle.scales)).values()))
    with pytest.raises(LegacyLayoutError, match="no M/F label"):
        build_merged(features, info, scales, 9)


def test_a_missing_code_or_dropped_column_is_a_layout_error(legacy_bundle) -> None:
    features = next(iter(pyreadr.read_r(str(legacy_bundle.features)).values()))
    info = next(iter(pyreadr.read_r(str(legacy_bundle.info)).values()))[["CODICE.ZIP", "sesso"]]
    scales = next(iter(pyreadr.read_r(str(legacy_bundle.scales)).values()))
    with pytest.raises(LegacyLayoutError, match="msg_MFprops.maschi"):
        build_merged(features.drop(columns=["msg_MFprops.maschi"]), info, scales, 9)
    with pytest.raises(LegacyLayoutError, match="CODICE.ZIP"):
        build_merged(features, info.drop(columns=["CODICE.ZIP"]), scales, 9)
    with pytest.raises(LegacyLayoutError, match="CODICE.ZIP"):
        build_merged(features, info, scales.drop(columns=["CODICE.ZIP"]), 9)


def test_an_r_integer_column_with_na_is_a_candidate_and_a_logical_one_is_not(
    legacy_bundle,
) -> None:
    features = next(iter(pyreadr.read_r(str(legacy_bundle.features)).values()))
    counts = [None if i % 50 == 7 else i % 9 for i in range(len(features))]
    flags = [None if i % 50 == 7 else i % 2 == 0 for i in range(len(features))]
    features["msg_n_user"] = pd.array(counts, dtype="Int32")  # R INTEGER with NA
    features["wall_freq_ore.09"] = pd.array(flags, dtype="boolean")  # R logical with NA
    pyreadr.write_rdata(str(legacy_bundle.features), features, df_name="dati")
    back = next(iter(pyreadr.read_r(str(legacy_bundle.features)).values()))
    assert back["msg_n_user"].dtype == object and back["wall_freq_ore.09"].dtype == object
    merged = load_legacy_2019(legacy_bundle.features, legacy_bundle.scales, legacy_bundle.info)
    assert merged.table["msg_n_user"].dtype == "float64"
    assert merged.table["msg_n_user"].isna().sum() == 7
    candidates, _ = candidate_columns(merged.table, r_split(324, SampleKind.REJECTION).train)
    assert "msg_n_user" in numeric_columns(merged.table) and "msg_n_user" in candidates
    assert "wall_freq_ore.09" not in numeric_columns(merged.table)


def test_a_code_and_its_lower_case_zip_name_collide_in_the_codes(legacy_bundle) -> None:
    features = next(iter(pyreadr.read_r(str(legacy_bundle.features)).values()))
    info = next(iter(pyreadr.read_r(str(legacy_bundle.info)).values()))
    plain, zipped = features["CODICE.ZIP"].iloc[9], features["CODICE.ZIP"].iloc[10]
    renamed = plain.lower() + ".zip"  # the same folder, written the other way
    features.iloc[10, features.columns.get_loc("CODICE.ZIP")] = renamed
    info.loc[info["CODICE.ZIP"] == zipped, "CODICE.ZIP"] = renamed  # keeps the label match
    pyreadr.write_rdata(str(legacy_bundle.features), features, df_name="dati")
    pyreadr.write_rdata(str(legacy_bundle.info), info, df_name="dati")
    merged = load_legacy_2019(legacy_bundle.features, legacy_bundle.scales, legacy_bundle.info)
    assert merged.codes.iloc[9] == merged.codes.iloc[10] == plain
    assert int(merged.codes.duplicated(keep=False).sum()) == 2


def test_the_numeric_columns_among_the_dropped_scale_block_are_counted(legacy_bundle) -> None:
    merged = load_legacy_2019(legacy_bundle.features, legacy_bundle.scales, legacy_bundle.info)
    assert merged.report["scale_columns_dropped_numeric"] == 0  # the fake block is text
