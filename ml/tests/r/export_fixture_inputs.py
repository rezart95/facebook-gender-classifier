"""Write the public inputs of the R fixtures as CSV (run by tools/r_fixtures.sh, never by pytest).

Only data/synthetic is read. The CSVs go to a temporary folder outside the repo; the R script
copies every value it uses into the JSON fixtures, so the Python tests never need these files.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

FIXTURE_SEED = 7
TRAIN_ROWS = 254
PEOPLE_COLUMNS = frozenset(
    {"pid", "wave", "gender", "age_band", "relationship", "has_messages", "has_survey"}
)
STATS_COLUMNS = ("msg_contacts_female_share", "msg_chars_mean", "msg_per_contact")


def synthetic_people(repo: Path) -> pd.DataFrame:
    features = pd.read_parquet(repo / "data" / "synthetic" / "features.parquet")
    people = pd.read_csv(repo / "data" / "synthetic" / "participants.csv", dtype={"pid": str})
    return people.merge(features, on="pid").sort_values("pid").reset_index(drop=True)


def model_slice(people: pd.DataFrame) -> pd.DataFrame:
    """254 people with messages and survey, the complete features, and five built columns."""
    rows = people[people["has_messages"] & people["has_survey"]].head(TRAIN_ROWS)
    rows = rows.reset_index(drop=True)
    features = [str(c) for c in rows.columns if c not in PEOPLE_COLUMNS]
    pool = [c for c in features if rows[c].notna().all() and rows[c].nunique() >= 10]
    rng = np.random.default_rng(FIXTURE_SEED)
    y = (rows["gender"] == "M").astype(float)
    frame = pd.DataFrame({"y": y}).join(rows[pool].astype(float))
    frame["near_sep"] = y + rng.normal(0.0, 0.35, len(y))
    frame["separated"] = y * 2.0 + rng.uniform(0.0, 1.0, len(y))
    frame["collinear_sum"] = frame[pool[0]] + frame[pool[1]]
    frame["double_third"] = 2.0 * frame[pool[2]]
    frame["constant"] = 1.0
    frame["noise"] = rng.normal(0.0, 1.0, len(y))
    holes = rng.uniform(size=len(y)) < 0.1
    frame["noise_missing"] = np.where(holes, np.nan, rng.normal(0.0, 1.0, len(y)))
    frame["signal_missing"] = np.where(holes, np.nan, y * 3.0 + rng.normal(0.0, 0.8, len(y)))
    return frame


def stats_slice(people: pd.DataFrame) -> pd.DataFrame:
    columns = ["gender", *STATS_COLUMNS, *[c for c in people.columns if c.startswith("gpius_")]]
    rows = people[people["has_messages"]][columns]
    return rows.dropna(subset=list(STATS_COLUMNS)).reset_index(drop=True)


def main(out_dir: str) -> None:
    repo = Path(__file__).resolve().parents[3]
    people = synthetic_people(repo)
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    model_slice(people).to_csv(target / "model_slice.csv", index=False, lineterminator="\n")
    stats_slice(people).to_csv(target / "stats_slice.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    main(sys.argv[1])
