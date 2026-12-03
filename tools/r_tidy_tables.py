"""One comparison per item of spec 2c §3.3: Python results tables against the tidy R JSON.

R writes each table as {column: [values]}; null stands for NA. Every function returns Checks.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import cast

import pandas as pd
from r_compare_rules import COEFFICIENT_P, EXACT, FIT, P_VALUE, Tolerance, close, metric_tolerance


@dataclass(frozen=True)
class Check:
    item: str
    ok: bool
    detail: str


def r_frame(columns: dict) -> pd.DataFrame:
    return pd.DataFrame({name: list(values) for name, values in columns.items()})


def number(value: object) -> float:
    """A JSON null (R's NA) and pandas' NaN both become NaN."""
    return math.nan if value is None else float(cast(float, value))


def value_check(item: str, python: object, r: object, tolerance: Tolerance) -> Check:
    ok = close(number(python), number(r), tolerance)
    return Check(item, ok, f"python {python!r}, R {r!r}")


def split_check(python: pd.DataFrame, r: dict) -> Check:
    python_test = set(python.loc[python["split"] == "test", "pid"].astype(str))
    r_test = set(r["test_pids"])
    ok = python_test == r_test
    return Check(
        "split: test S-IDs",
        ok,
        f"{len(python_test)} python, {len(r_test)} R, {len(python_test ^ r_test)} differ",
    )


def stepwise_checks(python: pd.DataFrame, r: dict) -> list[Check]:
    r_null = r_frame(r)
    r_null = r_null[r_null["path"] == "null"].reset_index(drop=True)
    moves, r_moves = (
        [
            (int(s), str(a), None if pd.isna(k) else str(k))
            for s, a, k in table[["step", "action", "feature_key"]].itertuples(index=False)
        ]
        for table in (python, r_null)
    )
    checks = [Check("stepwise null path: moves", moves == r_moves, f"{moves} vs {r_moves}")]
    if moves == r_moves:
        checks += [
            value_check(f"stepwise null path: aic at step {i}", a, b, FIT)
            for i, (a, b) in enumerate(zip(python["aic"], r_null["aic"], strict=True))
        ]
    return checks


def keyed_checks(
    item: str, python: pd.DataFrame, r: pd.DataFrame, key: str, rules: dict[str, Tolerance]
) -> list[Check]:
    python_keys, r_keys = list(python[key]), list(r[key])
    if sorted(map(str, python_keys)) != sorted(map(str, r_keys)):
        return [Check(f"{item}: rows", False, f"{len(python_keys)} python, {len(r_keys)} R")]
    joined = python.merge(r, on=key, suffixes=("_py", "_r"))
    return [
        value_check(f"{item}: {row[key]} {column}", row[f"{column}_py"], row[f"{column}_r"], rule)
        for _, row in joined.iterrows()
        for column, rule in rules.items()
    ]


def coefficient_checks(python: pd.DataFrame, r: dict) -> list[Check]:
    rules = {"estimate": FIT, "std_error": FIT, "stat": FIT, "p_value": COEFFICIENT_P}
    return keyed_checks("coefficients", python, r_frame(r), "feature_key", rules)


def threshold_checks(python: pd.DataFrame, r: dict) -> list[Check]:
    """Thresholds keyed rounded to the 0.01 grid: seq() and numpy differ by float noise."""
    python = python.assign(threshold=python["threshold"].round(2))
    r_table = r_frame(r).assign(threshold=lambda t: t["threshold"].round(2))
    rules: dict[str, Tolerance] = dict.fromkeys(("tp", "fp", "tn", "fn"), EXACT)
    return keyed_checks("thresholds", python, r_table, "threshold", rules)


def group_test_checks(python: pd.DataFrame, r: dict) -> list[Check]:
    r_table = r_frame(r)
    item = "group tests: then_test"
    joined = python.merge(r_table, on="feature_key", suffixes=("_py", "_r"))
    if len(joined) != len(python) or len(joined) != len(r_table):
        return [Check(f"{item}: rows", False, f"{len(python)} python, {len(r_table)} R")]
    wrong = joined[joined["then_test_py"] != joined["then_test_r"]]["feature_key"].tolist()
    checks = [Check(item, not wrong, f"{len(joined)} features, {len(wrong)} differ {wrong[:5]}")]
    rules = {"n_f": EXACT, "n_m": EXACT, "then_stat": FIT, "then_p": P_VALUE}
    checks += _failed_only(
        value_check(
            f"group tests: {row['feature_key']} {column}",
            row[f"{column}_py"],
            row[f"{column}_r"],
            rule,
        )
        for _, row in joined.iterrows()
        for column, rule in rules.items()
    )
    return checks


def _failed_only(checks: Iterable[Check]) -> list[Check]:
    """577 features x 4 columns: print a summary line plus any failure."""
    every = list(checks)
    failed = [check for check in every if not check.ok]
    return [Check("group tests: n, statistic, p", not failed, f"{len(every)} values")] + failed


def metric_checks(
    names: list[str], python: dict[str, float], r: dict[str, float | None]
) -> list[Check]:
    checks = []
    for name in names:
        tolerance = metric_tolerance(name)
        assert tolerance is not None
        if name not in python or name not in r:
            side = "python" if name not in python else "R"
            checks.append(Check(f"metric {name}", False, f"missing in {side}"))
            continue
        checks.append(value_check(f"metric {name}", python[name], r[name], tolerance))
    return checks
