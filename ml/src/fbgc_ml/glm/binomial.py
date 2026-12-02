"""The binomial family with the logit link, as R computes it (stats family.R and family.c).

`linkinv` and `mu_eta` clamp the linear predictor at +-30 the way family.c does, which keeps
fitted probabilities strictly inside (0, 1); `dev_resids` uses family.c's y*log(y/mu) form.
"""

from __future__ import annotations

import numpy as np

EPS = float(np.finfo(np.float64).eps)
THRESH = 30.0
MTHRESH = -30.0
INVEPS = 1.0 / EPS


def linkfun(mu: np.ndarray) -> np.ndarray:
    return np.log(mu / (1.0 - mu))


def linkinv(eta: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        clamped = np.where(eta < MTHRESH, EPS, np.where(eta > THRESH, INVEPS, np.exp(eta)))
    return clamped / (1.0 + clamped)


def mu_eta(eta: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore", invalid="ignore"):
        expo = np.exp(eta)
        derivative = expo / ((1.0 + expo) * (1.0 + expo))
    return np.where((eta > THRESH) | (eta < MTHRESH), EPS, derivative)


def variance(mu: np.ndarray) -> np.ndarray:
    return mu * (1.0 - mu)


def _y_log_y(y: np.ndarray, mu: np.ndarray | float) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(y != 0.0, y * np.log(y / mu), 0.0)


def dev_resids(y: np.ndarray, mu: np.ndarray | float) -> np.ndarray:
    return 2.0 * (_y_log_y(y, mu) + _y_log_y(1.0 - y, 1.0 - np.asarray(mu)))


def minus_twice_loglik(y: np.ndarray, mu: np.ndarray) -> float:
    """-2 * sum(dbinom(y, 1, mu, log = TRUE)) for 0/1 responses: the binomial `aic()` part."""
    return float(-2.0 * np.sum(np.where(y == 1.0, np.log(mu), np.log(1.0 - mu))))


def starting_mu(y: np.ndarray) -> np.ndarray:
    """binomInitialize with unit weights: mustart = (y + 0.5) / 2."""
    return (y + 0.5) / 2.0
