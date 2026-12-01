"""R's least-squares QR with limited pivoting (src/appl/dqrdc2.f and dqrls.f, R 4.6.2).

`dqrdc2` is Householder QR that never reorders columns for size: a column moves to the end
only when its remaining norm falls below `tol` times its original norm, so it is declared
aliased. That rule decides which glm terms get an NA coefficient, so it is ported exactly.
`dqrls` then solves R b = (Q'y)[:rank]; the coefficients past the rank are 0 (dqrls.f).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

SMALL_UPDATE = 1e-6  # dqrdc2: below this the column norm is recomputed, not downdated


@dataclass(frozen=True)
class LeastSquares:
    qr: np.ndarray  # Householder vectors below the diagonal, R on and above it
    qraux: np.ndarray
    rank: int
    pivot: np.ndarray  # pivot[i] = original column of position i (0-based)
    coefficients: np.ndarray  # in pivoted order, zeros past the rank


def _move_to_end(arrays: list[np.ndarray], start: int) -> None:
    for values in arrays:
        values[start:] = np.roll(values[start:], -1, axis=0)


def dqrdc2(x: np.ndarray, tol: float) -> tuple[np.ndarray, np.ndarray, int, np.ndarray]:
    """QR of `x` (n x p) as dqrdc2 computes it: (qr, qraux, rank, pivot)."""
    a = np.array(x, dtype=np.float64, copy=True)
    n, p = a.shape
    qraux = np.linalg.norm(a, axis=0) if n > 0 else np.zeros(p)
    # work(j,2) in dqrdc2: the original norm (1 for a zero column); work(j,1) is never read
    reference = np.where(qraux == 0.0, 1.0, qraux)
    pivot = np.arange(p)
    k = p + 1  # Fortran's 1-based bookkeeping: columns >= k are aliased
    for position in range(1, min(n, p) + 1):  # Fortran l
        col = position - 1
        while not (position >= k or qraux[col] >= reference[col] * tol):
            moved = a.T  # move column `col` to the end: rows of a.T are columns of a
            _move_to_end([moved, pivot, qraux, reference], col)
            k -= 1
        if position == n:
            continue
        nrmxl = float(np.linalg.norm(a[col:, col]))
        if nrmxl == 0.0:
            continue
        if a[col, col] != 0.0:
            nrmxl = math.copysign(nrmxl, a[col, col])
        a[col:, col] *= 1.0 / nrmxl
        a[col, col] = 1.0 + a[col, col]
        for j in range(col + 1, p):
            t = -float(a[col:, col] @ a[col:, j]) / a[col, col]
            a[col:, j] += t * a[col:, col]
            if qraux[j] != 0.0:
                tt = max(1.0 - (abs(a[col, j]) / qraux[j]) ** 2, 0.0)
                if abs(tt) >= SMALL_UPDATE:
                    qraux[j] = qraux[j] * math.sqrt(tt)
                else:
                    qraux[j] = float(np.linalg.norm(a[col + 1 :, j]))
        qraux[col] = a[col, col]
        a[col, col] = -nrmxl
    return a, qraux, min(k - 1, n), pivot


def qty(qr: np.ndarray, qraux: np.ndarray, rank: int, y: np.ndarray) -> np.ndarray:
    """Q'y from the Householder vectors (dqrsl with job 01000)."""
    n = qr.shape[0]
    result = np.array(y, dtype=np.float64, copy=True)
    for j in range(min(rank, n - 1)):
        if qraux[j] == 0.0:
            continue
        v = qr[j:, j].copy()
        v[0] = qraux[j]
        t = -float(v @ result[j:]) / v[0]
        result[j:] += t * v
    return result


def back_solve(qr: np.ndarray, rank: int, rhs: np.ndarray) -> np.ndarray:
    """Solve R b = rhs[:rank] with R upper triangular (dqrsl's job 00100)."""
    b = np.array(rhs[:rank], dtype=np.float64, copy=True)
    for j in range(rank - 1, -1, -1):
        b[j] /= qr[j, j]
        if j > 0:
            b[:j] -= b[j] * qr[:j, j]
    return b


def dqrls(x: np.ndarray, y: np.ndarray, tol: float) -> LeastSquares:
    """Least squares as R's C_Cdqrls: pivoted coefficients, zeros past the rank."""
    qr, qraux, rank, pivot = dqrdc2(x, tol)
    coefficients = np.zeros(x.shape[1])
    if rank > 0:
        coefficients[:rank] = back_solve(qr, rank, qty(qr, qraux, rank, y))
    return LeastSquares(qr, qraux, rank, pivot, coefficients)
