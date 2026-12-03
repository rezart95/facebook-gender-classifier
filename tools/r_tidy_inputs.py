"""Write the inputs of the tidy R reproduction (r-reference/tidy/) as CSV files.

Format conversion only, no analysis: the synthetic deck (data/synthetic, S-IDs) as
`people.csv` (pid, gender) and `features.csv` (pid plus every feature in catalogue order,
missing values as NA), the catalogue's 2019 names as `catalogue.csv` (key, legacy_name), and
`folds.csv` (pid, fold): the 10 CV folds of the training rows, which numpy draws (seed 2026)
and R cannot reproduce. Run by tools/r_tidy.sh into a temporary folder outside the repo.

    uv run python tools/r_tidy_inputs.py <output dir>
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from fbgc_ml.data.analysis import AnalysisData, load_synthetic
from fbgc_ml.replication.design import SYNTHETIC_SPLIT_SEED, r_split
from fbgc_ml.replication.flaws import fold_of
from fbgc_ml.rsample.sample import SampleKind

REPO = Path(__file__).resolve().parents[1]
FILES = ("people.csv", "features.csv", "catalogue.csv", "folds.csv")


def labelled_pids(data: AnalysisData) -> pd.Series:
    label = data.label()
    return pd.Series(label.index[label.notna().to_numpy()], name="pid")


def training_folds(data: AnalysisData) -> pd.DataFrame:
    """The 2019 split's training rows (S-ID order) and the CV fold of each."""
    pids = labelled_pids(data)
    split = r_split(len(pids), SampleKind.REJECTION, seed=SYNTHETIC_SPLIT_SEED)
    train = pids[split.train].reset_index(drop=True)
    return pd.DataFrame({"pid": train, "fold": fold_of(len(train))})


def input_tables(data: AnalysisData) -> dict[str, pd.DataFrame]:
    people = data.participants[["pid", "gender"]]
    features = data.features.reset_index(names="pid")
    catalogue = pd.DataFrame(
        [(spec.key, spec.legacy_name or "") for spec in data.catalogue.features],
        columns=["key", "legacy_name"],
    )
    return {
        "people.csv": people,
        "features.csv": features,
        "catalogue.csv": catalogue,
        "folds.csv": training_folds(data),
    }


def write_inputs(out: Path, data: AnalysisData) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name, table in input_tables(data).items():
        path = out / name
        table.to_csv(path, index=False, na_rep="NA", lineterminator="\n")
        written.append(path)
    return written


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: python tools/r_tidy_inputs.py <output dir>", file=sys.stderr)
        return 2
    out = Path(argv[0]).resolve()
    if out.is_relative_to(REPO):
        print("refusing: the CSV inputs are written outside the repo", file=sys.stderr)
        return 2
    for path in write_inputs(out, load_synthetic(REPO / "data" / "synthetic")):
        print(f"wrote {path.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
