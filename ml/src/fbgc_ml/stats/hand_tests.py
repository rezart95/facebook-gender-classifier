"""The three variables the thesis analysed by hand (chapter 1), with its transforms.

| section | 2019 column (tesi.R)                      | 2026 key                  | transform |
| §1.1    | msg_MFprops.femmine (dati[,13])           | msg_contacts_female_share | none      |
| §1.2    | msg_nchar_stats.nchar_per_text.Mean (8)   | msg_chars_mean            | none      |
| §1.3    | msg_mess_medi_friend (dati[,2])           | msg_per_contact           | log       |

Every statistic tesi.R printed is computed, plus the §1.1 correction: the thesis's
"confidence interval" was mean +- 1.96 SD (a reference range); the 95% confidence interval
for the mean is reported next to it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from fbgc_ml.stats.rtests import TestResult, shapiro_test, t_test, var_test, wilcox_test

HAND_VARIABLES = {
    "s1_1": ("msg_MFprops.femmine", "msg_contacts_female_share", "none"),
    "s1_2": ("msg_nchar_stats.nchar_per_text.Mean", "msg_chars_mean", "none"),
    "s1_3": ("msg_mess_medi_friend", "msg_per_contact", "log"),
}


def transformed(values: pd.Series, transform: str) -> pd.Series:
    if transform == "log":
        return pd.Series(np.log(values.where(values > 0)), index=values.index)
    return values


def _test(prefix: str, result: TestResult | None, stat_name: str) -> list[tuple[str, float]]:
    if result is None:
        return []
    out = [(f"{prefix}.{stat_name}", result.statistic), (f"{prefix}.p", result.p_value)]
    return out + [(f"{prefix}.df{i + 1}", value) for i, value in enumerate(result.parameter)]


def summary_metrics(prefix: str, x: np.ndarray) -> list[tuple[str, float]]:
    q1, median, q3 = np.percentile(x, [25, 50, 75])  # R's quantile type 7
    mean, sd = float(np.mean(x)), float(np.std(x, ddof=1))
    half_range = float(stats.norm.ppf(0.975)) * sd
    half_ci = float(stats.t.ppf(0.975, len(x) - 1)) * sd / float(np.sqrt(len(x)))
    return [
        (f"{prefix}.n", float(len(x))),
        (f"{prefix}.min", float(np.min(x))),
        (f"{prefix}.q1", float(q1)),
        (f"{prefix}.median", float(median)),
        (f"{prefix}.mean", mean),
        (f"{prefix}.sd", sd),
        (f"{prefix}.q3", float(q3)),
        (f"{prefix}.max", float(np.max(x))),
        (f"{prefix}.reference_range_low", mean - half_range),
        (f"{prefix}.reference_range_high", mean + half_range),
        (f"{prefix}.mean_ci_low", mean - half_ci),
        (f"{prefix}.mean_ci_high", mean + half_ci),
    ]


def hand_metrics(section: str, values: pd.Series, label: pd.Series) -> list[tuple[str, float]]:
    """All statistics of one chapter-1 variable; `label` is 1 for M, 0 for F."""
    transform = HAND_VARIABLES[section][2]
    x = transformed(values, transform)
    ok = x.notna() & label.notna()
    every = x[ok].to_numpy(dtype=float)
    m = x[ok & (label == 1.0)].to_numpy(dtype=float)
    f = x[ok & (label == 0.0)].to_numpy(dtype=float)
    out = summary_metrics(section, every)
    out += [(f"{section}.n_m", float(len(m))), (f"{section}.n_f", float(len(f)))]
    out += _test(f"{section}.shapiro_all", shapiro_test(every), "w")
    out += _test(f"{section}.shapiro_m", shapiro_test(m), "w")
    out += _test(f"{section}.shapiro_f", shapiro_test(f), "w")
    if len(m) > 1 and len(f) > 1:
        out += _test(f"{section}.var_test", var_test(m, f), "f")
        out += _test(f"{section}.student", t_test(m, f, equal_var=True), "t")
        out += _test(f"{section}.welch", t_test(m, f, equal_var=False), "t")
        out += _test(f"{section}.wilcox", wilcox_test(m, f), "w")
    return out


def hand_metric_frame(columns: dict[str, pd.Series], label: pd.Series) -> pd.DataFrame:
    """Metric rows (metric, repeat, fold, value) for every section whose column is given."""
    rows = [
        {"metric": name, "repeat": None, "fold": None, "value": float(value)}
        for section, values in columns.items()
        for name, value in hand_metrics(section, values, label)
    ]
    return pd.DataFrame(rows, columns=["metric", "repeat", "fold", "value"])
