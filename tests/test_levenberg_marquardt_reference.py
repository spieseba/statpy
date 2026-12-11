"""Trajectory comparison of statpy.statistics._levenberg_marquardt with scipy.optimize.least_squares(..., method="lm").

Run manually with ``uv run pytest -m scipy_reference``. Problems are the MINPACK ``lmder`` test set (Moré, Garbow &
Hillstrom, ACM TOMS 7, 17 (1981)) with the driver's problem sizes and starting points scaled by 1, 10 and 100.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import least_squares

from statpy.statistics._levenberg_marquardt import levenberg_marquardt

pytestmark = pytest.mark.scipy_reference


def _scipy_lm(residual, x0, max_nfev=None):
    jac = jax.jit(jax.jacfwd(residual))
    res_jit = jax.jit(residual)
    return least_squares(lambda x: np.asarray(res_jit(x), dtype=float), np.asarray(x0, dtype=float),
                         jac=lambda x: np.asarray(jac(x), dtype=float), method="lm", x_scale="jac", max_nfev=max_nfev)


def _solve(residual, x0, max_nfev=None):
    ref = _scipy_lm(residual, x0, max_nfev)
    res = jax.jit(lambda init: levenberg_marquardt(residual, init, max_nfev=max_nfev))(jnp.asarray(x0, dtype=float))
    return ref, res


def _assert_same_trajectory(residual, x0):
    ref, res = _solve(residual, x0)
    assert (int(res.status), int(res.nfev), int(res.njev)) == (ref.status, ref.nfev, ref.njev)
    np.testing.assert_allclose(np.asarray(res.x), ref.x, rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(float(res.cost), float(ref.cost), rtol=1e-8, atol=1e-20)


# --- MINPACK lmder test problems (residual(x), m, starting point) ---

def _linear_full_rank(n, m):
    def f(x):
        s = 2.0 * jnp.sum(x) / m + 1.0
        return jnp.concatenate([x - s, jnp.full(m - n, -s)])
    return f, np.ones(n)


def _linear_rank_one(n, m):
    def f(x):
        return jnp.arange(1, m + 1) * jnp.sum(jnp.arange(1, n + 1) * x) - 1.0
    return f, np.ones(n)


def _linear_rank_one_zero_columns_rows(n, m):
    def f(x):
        s = jnp.sum(jnp.arange(2, n) * x[1:n - 1])
        return jnp.concatenate([jnp.array([-1.0]), jnp.arange(1, m - 1) * s - 1.0, jnp.array([-1.0])])
    return f, np.ones(n)


def _rosenbrock(n, m):
    return (lambda x: jnp.array([10.0 * (x[1] - x[0] ** 2), 1.0 - x[0]])), np.array([-1.2, 1.0])


def _helical_valley(n, m):
    def f(x):
        safe_x0 = jnp.where(x[0] == 0, 1.0, x[0])
        theta = jnp.where(x[0] > 0, jnp.arctan(x[1] / safe_x0) / (2 * jnp.pi),
                          jnp.where(x[0] < 0, jnp.arctan(x[1] / safe_x0) / (2 * jnp.pi) + 0.5,
                                    jnp.copysign(0.25, x[1])))
        return jnp.array([10.0 * (x[2] - 10.0 * theta), 10.0 * (jnp.sqrt(x[0] ** 2 + x[1] ** 2) - 1.0), x[2]])
    return f, np.array([-1.0, 0.0, 0.0])


def _powell_singular(n, m):
    def f(x):
        return jnp.array([x[0] + 10.0 * x[1], jnp.sqrt(5.0) * (x[2] - x[3]), (x[1] - 2.0 * x[2]) ** 2,
                          jnp.sqrt(10.0) * (x[0] - x[3]) ** 2])
    return f, np.array([3.0, -1.0, 0.0, 1.0])


def _freudenstein_roth(n, m):
    def f(x):
        return jnp.array([-13.0 + x[0] + ((5.0 - x[1]) * x[1] - 2.0) * x[1],
                          -29.0 + x[0] + ((1.0 + x[1]) * x[1] - 14.0) * x[1]])
    return f, np.array([0.5, -2.0])


def _bard(n, m):
    y = jnp.array([0.14, 0.18, 0.22, 0.25, 0.29, 0.32, 0.35, 0.39, 0.37, 0.58, 0.73, 0.96, 1.34, 2.10, 4.39])
    u = jnp.arange(1.0, 16.0)
    v = 16.0 - u
    w = jnp.minimum(u, v)
    return (lambda x: y - (x[0] + u / (x[1] * v + x[2] * w))), np.ones(3)


def _kowalik_osborne(n, m):
    v = jnp.array([4.0, 2.0, 1.0, 0.5, 0.25, 0.167, 0.125, 0.1, 0.0833, 0.0714, 0.0625])
    y = jnp.array([0.1957, 0.1947, 0.1735, 0.16, 0.0844, 0.0627, 0.0456, 0.0342, 0.0323, 0.0235, 0.0246])
    return (lambda x: y - x[0] * (v ** 2 + x[1] * v) / (v ** 2 + x[2] * v + x[3])), np.array([0.25, 0.39, 0.415, 0.39])


def _meyer(n, m):
    y = jnp.array([34780.0, 28610.0, 23650.0, 19630.0, 16370.0, 13720.0, 11540.0, 9744.0, 8261.0, 7030.0, 6005.0,
                   5147.0, 4427.0, 3820.0, 3307.0, 2872.0])
    t = 45.0 + 5.0 * jnp.arange(1.0, 17.0)
    return (lambda x: x[0] * jnp.exp(x[1] / (t + x[2])) - y), np.array([0.02, 4000.0, 250.0])


def _watson(n, m):
    t = jnp.arange(1.0, 30.0) / 29.0
    powers = t[:, None] ** jnp.arange(n)

    def f(x):
        dsum = powers[:, :n - 1] @ (jnp.arange(1, n) * x[1:])
        return jnp.concatenate([dsum - (powers @ x) ** 2 - 1.0, jnp.array([x[0], x[1] - x[0] ** 2 - 1.0])])
    return f, np.zeros(n)


def _box_3d(n, m):
    t = 0.1 * jnp.arange(1.0, m + 1)
    return (lambda x: jnp.exp(-t * x[0]) - jnp.exp(-t * x[1]) - x[2] * (jnp.exp(-t) - jnp.exp(-10.0 * t))), \
        np.array([0.0, 10.0, 20.0])


def _jennrich_sampson(n, m):
    i = jnp.arange(1.0, m + 1)
    return (lambda x: 2.0 + 2.0 * i - (jnp.exp(i * x[0]) + jnp.exp(i * x[1]))), np.array([0.3, 0.4])


def _brown_dennis(n, m):
    t = jnp.arange(1.0, m + 1) / 5.0
    return (lambda x: (x[0] + t * x[1] - jnp.exp(t)) ** 2 + (x[2] + x[3] * jnp.sin(t) - jnp.cos(t)) ** 2), \
        np.array([25.0, 5.0, -5.0, -1.0])


def _chebyquad(n, m):
    i = jnp.arange(1, m + 1)
    integral = jnp.where(i % 2 == 0, 1.0 / (i.astype(float) ** 2 - 1.0), 0.0)

    def f(x):
        z = 2.0 * x - 1.0
        prev, cur, total = jnp.ones_like(z), z, []
        for _ in range(m):
            total.append(jnp.sum(cur))
            prev, cur = cur, 2.0 * z * cur - prev
        return jnp.stack(total) / n + integral
    return f, np.arange(1, n + 1) / (n + 1)


def _brown_almost_linear(n, m):
    def f(x):
        return jnp.concatenate([x[:-1] + jnp.sum(x) - (n + 1.0), jnp.array([jnp.prod(x) - 1.0])])
    return f, np.full(n, 0.5)


def _osborne_1(n, m):
    y = jnp.array([0.844, 0.908, 0.932, 0.936, 0.925, 0.908, 0.881, 0.850, 0.818, 0.784, 0.751, 0.718, 0.685, 0.658,
                   0.628, 0.603, 0.580, 0.558, 0.538, 0.522, 0.506, 0.490, 0.478, 0.467, 0.457, 0.448, 0.438, 0.431,
                   0.424, 0.420, 0.414, 0.411, 0.406])
    t = 10.0 * jnp.arange(33.0)
    return (lambda x: y - (x[0] + x[1] * jnp.exp(-t * x[3]) + x[2] * jnp.exp(-t * x[4]))), \
        np.array([0.5, 1.5, -1.0, 0.01, 0.02])


def _osborne_2(n, m):
    y = jnp.array([1.366, 1.191, 1.112, 1.013, 0.991, 0.885, 0.831, 0.847, 0.786, 0.725, 0.746, 0.679, 0.608, 0.655,
                   0.616, 0.606, 0.602, 0.626, 0.651, 0.724, 0.649, 0.649, 0.694, 0.644, 0.624, 0.661, 0.612, 0.558,
                   0.533, 0.495, 0.500, 0.423, 0.395, 0.375, 0.372, 0.391, 0.396, 0.405, 0.428, 0.429, 0.523, 0.562,
                   0.607, 0.653, 0.672, 0.708, 0.633, 0.668, 0.645, 0.632, 0.591, 0.559, 0.597, 0.625, 0.739, 0.710,
                   0.729, 0.720, 0.636, 0.581, 0.428, 0.292, 0.162, 0.098, 0.054])
    t = jnp.arange(65.0) / 10.0

    def f(x):
        return y - (x[0] * jnp.exp(-t * x[4]) + x[1] * jnp.exp(-(t - x[8]) ** 2 * x[5])
                    + x[2] * jnp.exp(-(t - x[9]) ** 2 * x[6]) + x[3] * jnp.exp(-(t - x[10]) ** 2 * x[7]))
    return f, np.array([1.3, 0.65, 0.65, 0.7, 0.6, 3.0, 5.0, 7.0, 2.0, 4.5, 5.5])


# (problem, n, m, number of starting points 1x, 10x, 100x) as in the MINPACK lmder test driver
_DRIVER = [
    (_linear_full_rank, 5, 10, 1), (_linear_full_rank, 5, 50, 1),
    (_linear_rank_one, 5, 10, 1), (_linear_rank_one, 5, 50, 1),
    (_linear_rank_one_zero_columns_rows, 5, 10, 1), (_linear_rank_one_zero_columns_rows, 5, 50, 1),
    (_rosenbrock, 2, 2, 3), (_helical_valley, 3, 3, 3), (_powell_singular, 4, 4, 3), (_freudenstein_roth, 2, 2, 3),
    (_bard, 3, 15, 3), (_kowalik_osborne, 4, 11, 3), (_meyer, 3, 16, 2),
    (_watson, 6, 31, 3), (_watson, 9, 31, 3), (_watson, 12, 31, 3),
    (_box_3d, 3, 10, 1), (_jennrich_sampson, 2, 10, 1), (_brown_dennis, 4, 20, 3),
    (_chebyquad, 1, 8, 3), (_chebyquad, 8, 8, 1), (_chebyquad, 9, 9, 1), (_chebyquad, 10, 10, 1),
    (_brown_almost_linear, 10, 10, 3), (_brown_almost_linear, 30, 30, 1), (_brown_almost_linear, 40, 40, 1),
    (_osborne_1, 5, 33, 1), (_osborne_2, 11, 65, 1),
]

_CASES = [
    pytest.param(problem, n, m, 10.0 ** k, id=f"{problem.__name__[1:]}-n{n}-m{m}-x0*{10 ** k}")
    for problem, n, m, tries in _DRIVER for k in range(tries)
]


# Cases whose trajectories differ from SciPy at rounding level; on the singular-minimum and drift cases SciPy itself
# changes when x0 changes by 1e-15.
_ROUNDING_CASES = {
    # rank-deficient Jacobian: x is free along the null space
    "linear_rank_one-n5-m10-x0*1": "non-unique",
    "linear_rank_one-n5-m50-x0*1": "non-unique",
    "linear_rank_one_zero_columns_rows-n5-m10-x0*1": "non-unique",
    "linear_rank_one_zero_columns_rows-n5-m50-x0*1": "non-unique",
    # same path; on the last step a stopping test is within rounding of its threshold
    "meyer-n3-m16-x0*1": "stop-edge",
    "watson-n9-m31-x0*100": "stop-edge",
    "watson-n12-m31-x0*1": "stop-edge",
    # minimum x = 0 with singular Jacobian: the stopping point is set by rounding
    "powell_singular-n4-m4-x0*1": "singular-minimum",
    "powell_singular-n4-m4-x0*10": "singular-minimum",
    "powell_singular-n4-m4-x0*100": "singular-minimum",
    # paths agree to ~1e-6 for hundreds of evaluations, then split; checked with max_nfev=2000 so that both converge
    "kowalik_osborne-n4-m11-x0*100": "drift",
    "meyer-n3-m16-x0*10": "drift",
    "brown_dennis-n4-m20-x0*1": "drift",
    "brown_dennis-n4-m20-x0*100": "drift",
}


@pytest.mark.parametrize(("problem", "n", "m", "scale"), _CASES)
def test_minpack_problems_match_scipy_lm(problem, n, m, scale, request):
    residual, x0 = problem(n, m)
    # MINPACK driver: scale the starting point, or set it to the scale if it is zero (Watson)
    x0 = scale * x0 if scale == 1 or np.any(x0) else np.full(n, scale)
    kind = _ROUNDING_CASES.get(request.node.callspec.id)
    if kind is None:
        _assert_same_trajectory(residual, x0)
        return
    ref, res = _solve(residual, x0, max_nfev=2000 if kind == "drift" else None)
    if kind == "non-unique":
        assert (int(res.status), int(res.nfev), int(res.njev)) == (ref.status, ref.nfev, ref.njev)
        # the residual vector of a linear problem is unique; parameters with zero Jacobian columns never move
        np.testing.assert_allclose(np.asarray(res.fun), ref.fun, rtol=1e-10, atol=1e-10)
        zero_columns = ~np.any(np.asarray(jax.jacfwd(residual)(jnp.asarray(x0, dtype=float))), axis=0)
        assert np.all(np.asarray(res.x)[zero_columns] == x0[zero_columns])
        assert np.all(ref.x[zero_columns] == x0[zero_columns])
    elif kind == "stop-edge":
        assert bool(res.success) and ref.success
        np.testing.assert_allclose(np.asarray(res.x), ref.x, rtol=0, atol=1e-7 * np.max(np.abs(ref.x)))
        np.testing.assert_allclose(float(res.cost), float(ref.cost), rtol=1e-8)
    elif kind == "singular-minimum":
        assert bool(res.success) and ref.success
        assert float(res.cost) < 1e-30 and ref.cost < 1e-30
    else:  # drift: both converge to the same minimum
        assert bool(res.success) and ref.success and int(res.status) == ref.status
        np.testing.assert_allclose(np.asarray(res.x), ref.x, rtol=0, atol=5e-4 * np.max(np.abs(ref.x)))
        np.testing.assert_allclose(float(res.cost), float(ref.cost), rtol=1e-8)


# --- Non-finite trial residuals ---

_T_SQRT = jnp.linspace(1.0, 4.0, 25)
_Y_SQRT = 1.5 * jnp.sqrt(_T_SQRT - 0.9) + 0.2


@pytest.mark.parametrize("x0", [[1.0, 0.0, 0.0], [3.0, -2.0, 1.0], [0.5, 0.5, 2.0]])
def test_nan_trial_residuals_match_scipy_lm(x0):
    # Trial steps with p[1] > t[0] give NaN residuals.
    _assert_same_trajectory(lambda p: _Y_SQRT - p[0] * jnp.sqrt(_T_SQRT - p[1]) - p[2], x0)


_T_EXP = jnp.array([0.5, 1.0, 2.0, 4.0, 10.0, 50.0, 200.0, 400.0, 800.0])
_Y_EXP = 2.0 * jnp.exp(-0.05 * _T_EXP)


@pytest.mark.parametrize("x0", [[0.2, 0.5], [0.5, 2.0]])
def test_overflowing_trial_residuals_match_scipy_lm(x0):
    # Trial steps with p[1] < 0 overflow several residuals to inf, which MINPACK's enorm turns into NaN.
    _assert_same_trajectory(lambda p: _Y_EXP - p[0] * jnp.exp(-p[1] * _T_EXP), x0)
