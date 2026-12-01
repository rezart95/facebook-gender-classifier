"""Rebuilding the 2019 merged table from a fake bundle (invented RData files only)."""

import pandas as pd
import pyreadr
import pytest

from fbgc_ml.data.legacy_2019 import LegacyLayoutError, build_merged, load_legacy_2019


def test_the_merged_table_has_the_2019_shape(legacy_bundle) -> None:
    merged = load_legacy_2019(legacy_bundle.features, legacy_bundle.scales, legacy_bundle.info)
    assert merged.table.shape == (324, 528 + 62 - 24)
    assert merged.label.tolist() == legacy_bundle.labels
    assert merged.report["info_duplicate_dropped"] == "second"
    assert merged.report["feature_duplicate_dropped"] == "second"
    assert merged.report["scale_rows_matched"] == 300
    assert merged.report["scale_columns_dropped_2019"] == legacy_bundle.scale_columns[33:57]


def test_nothing_from_the_info_table_but_the_label_survives(legacy_bundle) -> None:
    merged = load_legacy_2019(legacy_bundle.features, legacy_bundle.scales, legacy_bundle.info)
    assert "msg_MFprops.maschi" not in merged.table.columns
    assert not any(c in merged.table.columns for c in ("nome", "email", "sesso", "CODICE.ZIP"))
    cells = merged.table.to_numpy().ravel().tolist()
    assert not any(str(value).startswith("invented-") for value in cells)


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
    info = pd.concat([info.iloc[:300], info.iloc[[300]], info.iloc[301:]], ignore_index=True)
    info.loc[0, "sesso"] = "?"
    scales = next(iter(pyreadr.read_r(str(legacy_bundle.scales)).values()))
    with pytest.raises(LegacyLayoutError, match="no M/F label"):
        build_merged(features, info, scales, 9)
