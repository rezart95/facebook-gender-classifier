"""The dqrdc2/dqrls port: least squares, R's limited pivoting and the aliasing tolerance."""

import numpy as np

from fbgc_ml.glm.qr import dqrdc2, dqrls

TOL = 1e-7


def design(seed: int = 3, n: int = 40, p: int = 4) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.column_stack([np.ones(n), rng.normal(size=(n, p - 1))])


def test_full_rank_least_squares_matches_numpy() -> None:
    x = design()
    y = np.random.default_rng(4).normal(size=40)
    fit = dqrls(x, y, TOL)
    assert fit.rank == 4
    assert fit.pivot.tolist() == [0, 1, 2, 3]
    expected = np.linalg.lstsq(x, y, rcond=None)[0]
    np.testing.assert_allclose(fit.coefficients, expected, rtol=1e-12)


def test_r_is_the_triangular_factor_of_x() -> None:
    x = design()
    qr, _, rank, _ = dqrdc2(x, TOL)
    r = np.triu(qr[:rank, :rank])
    np.testing.assert_allclose(r.T @ r, x.T @ x, rtol=1e-10)


def test_a_collinear_column_moves_to_the_end_and_is_aliased() -> None:
    x = design()
    x = np.column_stack([x[:, 0], x[:, 1] + x[:, 2], x[:, 1], x[:, 2], x[:, 3]])
    fit = dqrls(x, np.arange(40.0), TOL)
    assert fit.rank == 4
    assert fit.pivot.tolist() == [0, 1, 2, 4, 3]  # column 3 = 1 - 2: the later one goes
    assert fit.coefficients[4] == 0.0


def test_a_zero_column_and_a_constant_column_are_aliased() -> None:
    x = design()
    x = np.column_stack([x[:, :2], np.zeros(40), np.full(40, 3.0), x[:, 2]])
    fit = dqrls(x, np.arange(40.0), TOL)
    assert fit.rank == 3
    assert sorted(fit.pivot[3:].tolist()) == [2, 3]


def test_the_tolerance_is_relative_to_the_column_norm() -> None:
    x = design()
    tiny = 1e-9 * np.random.default_rng(5).normal(size=40)
    almost = x[:, 1] * 1e6 + tiny * 1e6  # residual norm / norm ~ 1e-9 < tol: aliased
    clear = x[:, 1] + 1e-3 * x[:, 2] + 1e-3 * np.random.default_rng(6).normal(size=40)
    assert dqrls(np.column_stack([x[:, :2], almost]), np.ones(40), TOL).rank == 2
    assert dqrls(np.column_stack([x[:, :2], clear]), np.ones(40), TOL).rank == 3


def test_more_columns_than_rows_keeps_rank_at_most_n() -> None:
    x = np.random.default_rng(8).normal(size=(3, 5))
    fit = dqrls(x, np.ones(3), TOL)
    assert fit.rank == 3
    np.testing.assert_allclose(x @ fit.coefficients[np.argsort(fit.pivot)], np.ones(3))
