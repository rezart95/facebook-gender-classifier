"""The 2019 numbers to reproduce (thesis §1.1-1.3, §3.3 Fig. 3.1, §3.4 Figs 3.2-3.3).

THESIS_TERMS is the eight-term model of Fig. 3.1. In stepwise.R it is `fit_step22`: step() from
the null model, a hand-built five-term model (SCRIPT_START, marked "#NO"), step() from it
(`fit_step2`, nine terms), then `user_personal.incubo` removed by hand.
"""

from __future__ import annotations

import math

THESIS_TERMS = (
    "msg_MFprops.femmine",
    "msg_freq_ore.04",
    "others_personal.oppresso",
    "others_grp.conto",
    "wall_freq_ore.00",
    "wall_freq_giorni.domenic",
    "wall_azioni.w_nuovaFoto",
    "others_grp.senti",
)
SCRIPT_START = THESIS_TERMS[:5]
SCRIPT_STEP_TERMS = (*THESIS_TERMS, "user_personal.incubo")  # fit_step2
NULL_AIC = 248.2455
FINAL_AIC = 167.3831
TRAIN_ROWS = 254
# Fig. 3.1: term -> (estimate, standard error, z, p), rounded to 4 decimals
COEFFICIENTS = {
    "(Intercept)": (3.7102, 1.0806, 3.4336, 0.0006),
    "msg_MFprops.femmine": (-11.9588, 2.3050, -5.1882, 0.0000),
    "msg_freq_ore.04": (-1633.5915, 481.6668, -3.3915, 0.0007),
    "others_personal.oppresso": (13.9611, 4.3421, 3.2153, 0.0013),
    "others_grp.conto": (2.8414, 0.8510, 3.3390, 0.0008),
    "wall_freq_ore.00": (18.9403, 6.7674, 2.7988, 0.0051),
    "wall_freq_giorni.domenic": (6.1567, 2.0611, 2.9871, 0.0028),
    "wall_azioni.w_nuovaFoto": (-0.0046, 0.0027, -1.6950, 0.0901),
    "others_grp.senti": (-0.7020, 0.2467, -2.8457, 0.0044),
}
CONFUSION = {
    0.5: {"tn": 44, "fp": 5, "fn": 10, "tp": 3},
    0.42: {"tn": 44, "fp": 5, "fn": 7, "tp": 6},
}
TUNED_THRESHOLD = 0.42
# Chapter 1 (metric name of stats.hand_tests -> value as printed, and its decimals)
HAND = {
    "s1_1.shapiro_all.w": (0.99618, 5),
    "s1_1.shapiro_all.p": (0.6263, 4),
    "s1_1.reference_range_low": (0.2721257, 3),  # tesi.R typed the mean as 0.5518
    "s1_1.reference_range_high": (0.8314743, 3),
    "s1_1.shapiro_m.w": (0.98332, 5),
    "s1_1.shapiro_m.p": (0.5505, 4),
    "s1_1.shapiro_f.w": (0.99634, 5),
    "s1_1.shapiro_f.p": (0.8073, 4),
    "s1_1.var_test.f": (0.82224, 5),
    "s1_1.var_test.p": (0.3593, 4),
    "s1_1.student.t": (-5.336, 3),
    "s1_1.student.df1": (322, 0),
    "s1_1.n_m": (63, 0),
    "s1_1.n_f": (261, 0),
    "s1_2.shapiro_all.w": (0.89466, 5),
    "s1_2.shapiro_m.w": (0.76537, 5),
    "s1_2.shapiro_f.w": (0.9126, 4),
    "s1_2.wilcox.w": (5685, 0),
    "s1_3.shapiro_all.w": (0.97943, 5),
    "s1_3.shapiro_m.w": (0.97639, 5),
    "s1_3.shapiro_m.p": (0.2663, 4),
    "s1_3.shapiro_f.w": (0.97635, 5),
    "s1_3.shapiro_f.p": (0.0002473, 7),
    "s1_3.var_test.f": (0.90891, 5),
    "s1_3.var_test.p": (0.6663, 4),
    "s1_3.student.t": (1.1908, 4),
    "s1_3.student.p": (0.2346, 4),
    "s1_3.wilcox.w": (8939.5, 1),
    "s1_3.wilcox.p": (0.2823, 4),
}


def null_aic(n_male: int, n: int = TRAIN_ROWS) -> float:
    """AIC of the intercept-only binomial model with n_male ones among n rows."""
    p = n_male / n
    return 2.0 - 2.0 * (n_male * math.log(p) + (n - n_male) * math.log(1 - p))


def training_males_from_null_aic(aic: float = NULL_AIC, n: int = TRAIN_ROWS) -> int:
    """The number of M training rows that gives the thesis's null AIC."""
    return min(range(1, n), key=lambda k: abs(null_aic(k, n) - aic))


def matches(value: float, printed: float, decimals: int) -> bool:
    """`value` rounds to what the thesis printed (half a unit in the last printed place)."""
    return abs(value - printed) <= 0.5 * 10.0**-decimals + 1e-12
