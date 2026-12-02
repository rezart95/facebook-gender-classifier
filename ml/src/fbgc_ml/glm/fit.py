"""A port of R's `glm.fit` for the binomial family with unit weights (stats glm.R, R 4.6.2).

IRLS from mustart = (y + 0.5) / 2; each iteration solves the weighted least squares with
`dqrls` at tolerance min(1e-7, epsilon / 1000); convergence when
|dev - devold| / (0.1 + |dev|) < epsilon (1e-8), at most 25 iterations; step halving when the
deviance is not finite. Aliased columns get NaN coefficients (R's NA). The warnings carry R's
own wording.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from fbgc_ml.glm import binomial
from fbgc_ml.glm.qr import LeastSquares, dqrls

EPSILON = 1e-8
MAXIT = 25
QR_TOL = min(1e-7, EPSILON / 1000)
NOT_CONVERGED = "glm.fit: algorithm did not converge"
AT_BOUNDARY = "glm.fit: algorithm stopped at boundary value"
FITTED_ZERO_ONE = "glm.fit: fitted probabilities numerically 0 or 1 occurred"


class GlmError(ValueError):
    """glm.fit stopped with an error (R's stop())."""


@dataclass(frozen=True)
class GlmFit:
    names: list[str]
    coefficients: np.ndarray  # original column order, NaN where aliased
    rank: int
    pivot: np.ndarray
    r_matrix: np.ndarray  # R of the last IRLS iteration, pivoted order (summary.glm uses it)
    deviance: float
    null_deviance: float
    aic: float
    iterations: int
    converged: bool
    boundary: bool
    fitted: np.ndarray
    n: int
    warnings: list[str] = field(default_factory=list)

    @property
    def aliased(self) -> list[str]:
        return [
            name
            for name, value in zip(self.names, self.coefficients, strict=True)
            if np.isnan(value)
        ]

    @property
    def fitted_at_zero_or_one(self) -> bool:
        return FITTED_ZERO_ONE in self.warnings


def _halve_until_finite(x: np.ndarray, y: np.ndarray, start: np.ndarray, coefold: np.ndarray):
    for _ in range(MAXIT):
        start = (start + coefold) / 2.0
        eta = x @ start
        mu = binomial.linkinv(eta)
        dev = float(np.sum(binomial.dev_resids(y, mu)))
        if np.isfinite(dev):
            return start, eta, mu, dev
    raise GlmError("inner loop 1; cannot correct step size")


def glm_fit(x: np.ndarray, y: np.ndarray, names: Sequence[str]) -> GlmFit:
    """`glm.fit(x, y, family = binomial())`; `x` already holds the intercept column."""
    n, p = x.shape
    eta = binomial.linkfun(binomial.starting_mu(y))
    mu = binomial.linkinv(eta)
    devold = float(np.sum(binomial.dev_resids(y, mu)))
    coefold: np.ndarray | None = None
    start = np.zeros(p)
    conv = boundary = False
    warnings: list[str] = []
    least: LeastSquares | None = None
    iteration = 0
    dev = devold
    for iteration in range(1, MAXIT + 1):
        derivative = binomial.mu_eta(eta)
        z = eta + (y - mu) / derivative
        w = np.sqrt(derivative**2 / binomial.variance(mu))
        least = dqrls(x * w[:, None], z * w, QR_TOL)
        if not np.all(np.isfinite(least.coefficients)):
            warnings.append(f"non-finite coefficients at iteration {iteration}")
            break
        if n < least.rank:
            raise GlmError(f"X matrix has rank {least.rank}, but only {n} observations")
        start = np.zeros(p)
        start[least.pivot] = least.coefficients
        eta = x @ start
        mu = binomial.linkinv(eta)
        dev = float(np.sum(binomial.dev_resids(y, mu)))
        boundary = False
        if not np.isfinite(dev):
            if coefold is None:
                raise GlmError("no valid set of coefficients has been found")
            warnings.append("step size truncated due to divergence")
            start, eta, mu, dev = _halve_until_finite(x, y, start, coefold)
            boundary = True
        if abs(dev - devold) / (0.1 + abs(dev)) < EPSILON:
            conv = True
            break
        devold = dev
        coefold = start
    assert least is not None
    if not conv:
        warnings.append(NOT_CONVERGED)
    if boundary:
        warnings.append(AT_BOUNDARY)
    tiny = 10 * binomial.EPS
    if np.any(mu > 1 - tiny) or np.any(mu < tiny):
        warnings.append(FITTED_ZERO_ONE)
    coefficients = start.astype(float).copy()
    coefficients[least.pivot[least.rank :]] = np.nan
    nulldev = float(np.sum(binomial.dev_resids(y, float(np.mean(y)))))
    aic = binomial.minus_twice_loglik(y, mu) + 2 * least.rank
    return GlmFit(
        names=list(names),
        coefficients=coefficients,
        rank=least.rank,
        pivot=least.pivot,
        r_matrix=np.triu(least.qr[: min(n, p), :p]),
        deviance=dev,
        null_deviance=nulldev,
        aic=aic,
        iterations=iteration,
        converged=conv,
        boundary=boundary,
        fitted=mu,
        n=n,
        warnings=warnings,
    )
