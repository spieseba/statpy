"""Reference tests for statpy.statistics._levenberg_marquardt against scipy.optimize.least_squares(..., method="lm")."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import least_squares

from statpy.statistics._levenberg_marquardt import levenberg_marquardt


def _scipy_lm(residual, x0, **kwargs):
    jac = jax.jit(jax.jacfwd(residual))
    res_jit = jax.jit(residual)
    return least_squares(
        lambda x: np.asarray(res_jit(x), dtype=float),
        np.asarray(x0, dtype=float),
        jac=lambda x: np.asarray(jac(x), dtype=float),
        method="lm",
        x_scale="jac",
        **kwargs,
    )


_T_EXP = jnp.arange(1, 15, dtype=float)
_Y_TWO_STATE = 1.4 * jnp.exp(-0.30 * _T_EXP) + 0.9 * jnp.exp(-0.75 * _T_EXP)
_MASK = jnp.array([0.0, 1.0, 0.0, 1.0, 1.0])
_T_MASK = jnp.linspace(0.4, 3.6, 12)
_Y_MASK = 2.4 * jnp.exp(-0.75 * _T_MASK) + 0.35 * _T_MASK

_PROBLEMS = [
    pytest.param(
        lambda x: jnp.array([10.0 * (x[1] - x[0] ** 2), 1.0 - x[0]]),
        [-1.2, 1.0],
        id="rosenbrock",
    ),
    pytest.param(
        lambda x: jnp.array([1e4 * x[0] * x[1] - 1.0, jnp.exp(-x[0]) + jnp.exp(-x[1]) - 1.0001]),
        [0.0, 1.0],
        id="badly-scaled",
    ),
    pytest.param(
        lambda x: jnp.array([x[0] - 1.0 + 0.2 * x[1] ** 2, x[1] - 2.0 - 0.1 * x[0] ** 2, 5.0 + x[0] * x[1]]),
        [0.0, 0.0],
        id="nonzero-residual",
    ),
    pytest.param(
        lambda p: _Y_TWO_STATE - (p[0] * jnp.exp(-p[1] * _T_EXP) + p[2] * jnp.exp(-p[3] * _T_EXP)),
        [1.1, 0.25, 0.6, 0.65],
        id="two-state-exp",
    ),
    pytest.param(
        lambda p: _Y_MASK - ((_MASK * p)[1] * jnp.exp(-(_MASK * p)[3] * _T_MASK) + (_MASK * p)[4] * _T_MASK
                             + (_MASK * p)[0] * jnp.cos(_T_MASK) + (_MASK * p)[2] * _T_MASK ** 2),
        [-9.5, 1.7, 42.0, 0.5, 0.1],
        id="masked-zero-columns",
    ),
]


@pytest.mark.parametrize(("residual", "x0"), _PROBLEMS)
def test_matches_scipy_lm(residual, x0):
    ref = _scipy_lm(residual, x0)
    res = jax.jit(lambda init: levenberg_marquardt(residual, init))(jnp.asarray(x0, dtype=float))
    assert bool(res.success) and ref.success
    assert int(res.status) == ref.status
    assert int(res.nfev) == ref.nfev
    assert int(res.njev) == ref.njev
    np.testing.assert_allclose(np.asarray(res.x), ref.x, rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(float(res.cost), float(ref.cost), rtol=1e-10, atol=1e-14)


@pytest.mark.parametrize(("ftol", "xtol", "gtol", "expected_status"), [
    (1e-3, 1e-13, 1e-13, 2),
    (1e-13, 1e-3, 1e-13, 3),
    (1e-13, 1e-13, 1e-2, 1),
])
def test_individual_tolerances_match_scipy_lm(ftol, xtol, gtol, expected_status):
    fn = lambda x: jnp.array([x[0] - 1.0 + 0.2 * x[1] ** 2, x[1] - 2.0 - 0.1 * x[0] ** 2, 5.0 + x[0] * x[1]])
    ref = _scipy_lm(fn, [0.0, 0.0], ftol=ftol, xtol=xtol, gtol=gtol)
    res = levenberg_marquardt(fn, jnp.zeros(2), ftol=ftol, xtol=xtol, gtol=gtol)
    assert int(res.status) == ref.status == expected_status and int(res.nfev) == ref.nfev


def test_collinear_columns_converge_to_scipy_cost():
    # Interior collinear column (2 * c0, c0, 0.3 * c2): x is non-unique along [1, -2, 0], but A @ x and cost match.
    c0, c2 = jnp.sin(_T_MASK), jnp.cos(_T_MASK)
    design = jnp.column_stack([2.0 * c0, c0, 0.3 * c2])
    target = design @ jnp.array([1.0, 0.5, -2.0])
    residual = lambda x: design @ x - target
    ref = _scipy_lm(residual, [0.0, 0.0, 0.0])
    res = jax.jit(lambda init: levenberg_marquardt(residual, init))(jnp.zeros(3))
    assert bool(res.success)
    np.testing.assert_allclose(np.asarray(design @ res.x), target, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(float(res.cost), float(ref.cost), atol=1e-24)


def test_vmap_replicates_match_scipy_lm():
    rng = np.random.default_rng(5)
    y_batch = np.asarray(_Y_MASK) * (1.0 + 0.01 * rng.standard_normal((4, len(_T_MASK))))
    # Distinct starting distances -> distinct trajectories (nfev = 4, 5, 7, 10; njev = 3, 4, 6, 8) in one vmap batch.
    x0_batch = np.array([
        [-1.0, 2.38,  3.0, 0.74, 0.35],
        [-3.0, 2.00,  7.0, 0.60, 0.20],
        [ 5.0, 1.20, -4.0, 0.35, -0.50],
        [-6.0, 0.60,  8.0, 1.50, 1.10],
    ])

    def residual(p, y):
        mp = _MASK * p
        return y - (mp[1] * jnp.exp(-mp[3] * _T_MASK) + mp[4] * _T_MASK + mp[0] + mp[2] * _T_MASK ** 2)

    solve = jax.jit(jax.vmap(lambda y, x0: levenberg_marquardt(lambda p: residual(p, y), x0)))
    batched = solve(jnp.asarray(y_batch), jnp.asarray(x0_batch))
    refs = [_scipy_lm(lambda p, y=y: residual(p, y), x0) for y, x0 in zip(y_batch, x0_batch)]
    assert np.all(np.asarray(batched.success))
    assert batched.nfev.tolist() == [r.nfev for r in refs]
    assert batched.njev.tolist() == [r.njev for r in refs]
    np.testing.assert_allclose(np.asarray(batched.x), [r.x for r in refs], rtol=1e-7, atol=1e-9)


def test_overflowing_trial_step_and_failure_statuses():
    # First Gauss-Newton step from [0.2, 0.5] jumps to m < 0 and overflows exp(-m * 800) to +Inf.
    t = jnp.array([0.5, 1.0, 2.0, 4.0, 10.0, 50.0, 200.0, 800.0])
    y = 2.0 * jnp.exp(-0.05 * t)
    res = jax.jit(lambda init: levenberg_marquardt(lambda p: y - p[0] * jnp.exp(-p[1] * t), init))(jnp.array([0.2, 0.5]))
    assert bool(res.success)
    np.testing.assert_allclose(np.asarray(res.x), [2.0, 0.05], rtol=1e-8)

    stopped = levenberg_marquardt(lambda x: jnp.array([10.0 * (x[1] - x[0] ** 2), 1.0 - x[0]]),
                                  jnp.array([-1.2, 1.0]), max_nfev=2)
    assert not bool(stopped.success) and int(stopped.status) == 0

    bad_init = levenberg_marquardt(lambda x: x, jnp.array([jnp.nan, 1.0]))
    assert not bool(bad_init.success) and int(bad_init.status) == -1
