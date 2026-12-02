"""Rebuild the 2019 `merge.dati` (r-reference/original/stepwise.R), keeping only what it used.

1. Drop the duplicated row of the info table (row 301) and of the feature table (row 283),
   at the positions the 2019 script dropped; the report says which occurrence each was.
2. Join info and scales onto the feature table with R's `match` (exact codes, first match),
   keeping the feature table's row order.
3. Drop `msg_MFprops.maschi`, the code columns and the scale columns the script removed by
   position (X.train columns 569-592 = scale columns 34-57); the info columns at 529-535
   are never loaded. The label is `sesso`, coded M = 1.
4. R integer columns with an NA (pyreadr gives them dtype object) become float64, so they stay
   candidates as under R's is.numeric(); logical columns with an NA do not.
Codes stay in memory (for P-ID matching); nothing here is written anywhere.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from fbgc_ml.data.r_types import integers_as_float, is_r_numeric
from fbgc_pipeline.survey.scales import read_scale_file
from fbgc_pipeline.validate.legacy_table import (
    LEGACY_CODE_COLUMN,
    normalise_codes,
    read_legacy_gender_rows,
    read_legacy_table,
)

DUPLICATE_FEATURE_ROW = 283  # 1-based, stepwise.R: dati = dati[-283, ]
DUPLICATE_INFO_ROW = 301  # 1-based, stepwise.R: dati.info = dati.info[-301, ]
DROPPED_FEATURE = "msg_MFprops.maschi"
INFO_COLUMNS = 9  # stepwise.R: "somma colonne: 530+9+63"
FEATURE_COLUMNS = 528  # X.train columns before the info block (530 minus code and maschi)
SCALE_COLUMNS = 62  # the scale file without its code column
DROPPED_SCALE_BLOCK = slice(33, 57)  # X.train 569:592 minus the 535 columns before the scales


class LegacyLayoutError(ValueError):
    """The 2019 files do not have the layout the 2019 script relied on (counts only)."""


@dataclass(frozen=True)
class Legacy2019:
    table: pd.DataFrame = field(repr=False)  # merged explanatory columns, 2019 row order
    label: pd.Series  # 1.0 for M, 0.0 for F
    codes: pd.Series = field(repr=False)  # normalised folder codes, in memory only
    report: dict[str, object] = field(default_factory=dict)


def require_columns(frame: pd.DataFrame, names: list[str], what: str) -> None:
    missing = [name for name in names if name not in frame.columns]
    if missing:
        raise LegacyLayoutError(f"{what}: {len(missing)} expected column(s) missing: {missing}")


def drop_duplicate_row(frame: pd.DataFrame, position: int, what: str) -> tuple[pd.DataFrame, str]:
    """Drop the 1-based `position`, which must hold a code that appears more than once."""
    codes = frame[LEGACY_CODE_COLUMN].astype(str).reset_index(drop=True)
    if not 1 <= position <= len(codes):
        raise LegacyLayoutError(f"{what}: row {position} does not exist ({len(codes)} rows)")
    same = codes.index[codes == codes.iloc[position - 1]].tolist()
    if len(same) < 2:
        raise LegacyLayoutError(f"{what}: row {position} is not a duplicated code")
    occurrence = "first" if same[0] == position - 1 else "second"
    return frame.drop(frame.index[position - 1]).reset_index(drop=True), occurrence


def r_match(values: pd.Series, table: pd.Series) -> pd.Series:
    """R's match(): the position of the first exact match in `table`, NaN when absent."""
    first = pd.Series(range(len(table)), index=table.astype(str).to_numpy())
    first = first[~first.index.duplicated(keep="first")]
    return values.astype(str).map(first)


def scale_part(scales: pd.DataFrame, rows: pd.Series) -> tuple[pd.DataFrame, list[str]]:
    columns = [str(c) for c in scales.columns if str(c) != LEGACY_CODE_COLUMN]
    if len(columns) != SCALE_COLUMNS:
        raise LegacyLayoutError(f"the scale file has {len(columns)} columns, not {SCALE_COLUMNS}")
    dropped = columns[DROPPED_SCALE_BLOCK]
    kept = [c for c in columns if c not in dropped]
    picked = scales[kept].reset_index(drop=True).reindex(rows.to_numpy())
    return picked.reset_index(drop=True), dropped


def build_merged(
    features: pd.DataFrame,
    info: pd.DataFrame,
    scales: pd.DataFrame,
    info_width: int,
    feature_row: int = DUPLICATE_FEATURE_ROW,
    info_row: int = DUPLICATE_INFO_ROW,
) -> Legacy2019:
    if info_width != INFO_COLUMNS:
        raise LegacyLayoutError(f"the info table has {info_width} columns, not {INFO_COLUMNS}")
    require_columns(info, [LEGACY_CODE_COLUMN, "sesso"], "the info table")
    require_columns(features, [LEGACY_CODE_COLUMN, DROPPED_FEATURE], "the feature table")
    require_columns(scales, [LEGACY_CODE_COLUMN], "the scale file")
    info, info_dropped = drop_duplicate_row(info, info_row, "info table")
    features, feature_dropped = drop_duplicate_row(features, feature_row, "feature table")
    codes = features[LEGACY_CODE_COLUMN].astype(str)
    label_rows = r_match(codes, info[LEGACY_CODE_COLUMN])
    sesso = info["sesso"].astype(str).reindex(label_rows.to_numpy()).reset_index(drop=True)
    label = sesso.map({"M": 1.0, "F": 0.0})
    if label.isna().any():
        raise LegacyLayoutError(f"{int(label.isna().sum())} feature rows have no M/F label")
    scale_rows = r_match(codes, scales[LEGACY_CODE_COLUMN])
    scale_values, dropped = scale_part(scales, scale_rows)
    own = features.drop(columns=[LEGACY_CODE_COLUMN, DROPPED_FEATURE]).reset_index(drop=True)
    if own.shape[1] != FEATURE_COLUMNS:
        raise LegacyLayoutError(
            f"the feature table has {own.shape[1]} columns, not {FEATURE_COLUMNS}"
        )
    clash = sorted(set(own.columns) & set(scale_values.columns))
    scale_values = scale_values.rename(columns={name: f"{name}.1" for name in clash})
    table = integers_as_float(pd.concat([own, scale_values], axis=1)).copy()  # one block
    dropped_numeric = integers_as_float(scales[dropped]).apply(is_r_numeric).sum()
    normalised = normalise_codes(features[LEGACY_CODE_COLUMN]).reset_index(drop=True)
    report: dict[str, object] = {
        "rows": len(table),
        "info_duplicate_dropped": info_dropped,
        "feature_duplicate_dropped": feature_dropped,
        "labels": {"M": int((label == 1.0).sum()), "F": int((label == 0.0).sum())},
        "scale_rows_matched": int(scale_rows.notna().sum()),
        "scale_rows_matched_after_normalising": int(
            normalised.isin(set(normalise_codes(scales[LEGACY_CODE_COLUMN]))).sum()
        ),
        "scale_columns_dropped_2019": dropped,
        "scale_columns_dropped_numeric": int(dropped_numeric),
        "scale_name_clashes": clash,
        "columns": int(table.shape[1]),
    }
    return Legacy2019(table, label.astype("float64"), normalised, report)


def load_legacy_2019(features_path: Path, scales_path: Path, info_path: Path) -> Legacy2019:
    """Read the three 2019 files (private zone) and rebuild the merged table in memory."""
    info, width = read_legacy_gender_rows(info_path)
    return build_merged(read_legacy_table(features_path), info, read_scale_file(scales_path), width)
