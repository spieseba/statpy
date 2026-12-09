"""Least-squares fit tests for Migrad and Levenberg-Marquardt (JAX and SciPy)."""

import jax.numpy as jnp
import numpy as np
import pytest
from numba import njit
from scipy.linalg import block_diag

from statpy.qcd.correlator import models, numba_models
from statpy.simulation import ar1
from statpy.statistics import bootstrap, least_squares
from statpy.variable import Layout, Variable

T = np.arange(10)
TRUE_P = np.array([1.5, 0.3])
N_CFG = 8
N_BOOT = 5


@njit
def _model(t, p):
    return p[0] * np.exp(-p[1] * t)


def _jnp_model(t, p):
    return p[0] * jnp.exp(-p[1] * t)


_MINIMIZER_CASES = [
    pytest.param("migrad", None, id="migrad"),
    pytest.param("migrad", _model, id="migrad-numba"),
    pytest.param("levenberg-marquardt-jax", None, id="levenberg-marquardt-jax"),
    pytest.param("levenberg-marquardt-scipy", None, id="levenberg-marquardt-scipy"),
    pytest.param("levenberg-marquardt-scipy", _model, id="levenberg-marquardt-scipy-numba"),
]


@pytest.mark.parametrize(("minimizer", "numba_model"), _MINIMIZER_CASES)
def test_fit_recovers_parameters_of_central_value_and_replicates(minimizer, numba_model):
    rng = np.random.default_rng(3)
    jackknife_p = TRUE_P * (1 + 0.01 * rng.standard_normal((N_CFG, 2)))
    bootstrap_p = TRUE_P * (1 + 0.01 * rng.standard_normal((N_BOOT, 2)))
    v = Variable.from_results(
        layout=Layout("test", np.arange(N_CFG)), central_value=_model(T, TRUE_P),
        jackknife_replicates=np.array([_model(T, p) for p in jackknife_p]),
        bootstrap_replicates=np.array([_model(T, p) for p in bootstrap_p]),
    )
    fit = v.least_squares_fit(_jnp_model, T, [1.0, 0.2], weight_matrix=np.eye(len(T)),
                              minimizer=minimizer, numba_model=numba_model, tolerance=1e-8)
    np.testing.assert_allclose(fit.parameters.central_value, TRUE_P, rtol=1e-5)
    assert fit.parameters.jackknife_replicates is not None and fit.parameters.bootstrap_replicates is not None
    np.testing.assert_allclose(fit.parameters.jackknife_replicates, jackknife_p, rtol=1e-5)
    np.testing.assert_allclose(fit.parameters.bootstrap_replicates, bootstrap_p, rtol=1e-5)
    assert fit.chi2 < 1e-8
    assert fit.dof == len(T) - 2


def test_parameter_jacobian_matches_exact_reference_at_zero_residual():
    """At zero residual, dp/dy = (J^T W J)^-1 J^T W with J = dmodel/dp."""
    y = np.asarray(_jnp_model(T, TRUE_P))
    a = np.random.default_rng(0).normal(size=(len(T), len(T)))
    weight_matrix = a @ a.T + np.eye(len(T))
    residual = least_squares.weighted_residual(_jnp_model, T, weight_matrix=weight_matrix)
    J = np.stack([np.exp(-TRUE_P[1] * T), -TRUE_P[0] * T * np.exp(-TRUE_P[1] * T)], axis=1)
    expected = np.linalg.solve(J.T @ weight_matrix @ J, J.T @ weight_matrix)
    (jacobian,) = least_squares.parameter_jacobians(residual, TRUE_P, y)
    np.testing.assert_allclose(jacobian, expected, rtol=1e-12)


@pytest.mark.parametrize(("minimizer", "numba_model"), _MINIMIZER_CASES)
def test_correlated_fit_satisfies_normal_equations_and_quadratic_form(minimizer, numba_model):
    """At the minimum of (f(p) - y)^T W (f(p) - y), J(p)^T W (f(p) - y) = 0 and chi2 = (f(p) - y)^T W (f(p) - y)."""
    rng = np.random.default_rng(1)
    a = rng.normal(size=(len(T), len(T)))
    weight_matrix = a @ a.T + np.eye(len(T))
    y = _model(T, TRUE_P) * (1 + 0.02 * rng.normal(size=len(T)))
    v = Variable.from_results(layout=Layout("test", np.arange(N_CFG)), central_value=y)
    fit = v.least_squares_fit(_jnp_model, T, [1.0, 0.2], minimizer=minimizer, numba_model=numba_model,
                              weight_matrix=weight_matrix, tolerance=1e-10)
    p = fit.parameters.central_value
    delta = _model(T, p) - y
    J = np.stack([np.exp(-p[1] * T), -p[0] * T * np.exp(-p[1] * T)], axis=1)
    # Migrad stops at EDM ~ g^T H^-1 g < 1e-3 * tol = 1e-13, so |J^T W delta| = O(sqrt(EDM * ||H||)) ~ 1e-6
    np.testing.assert_allclose(J.T @ weight_matrix @ delta, 0.0, atol=1e-5)
    np.testing.assert_allclose(fit.chi2, float(delta @ weight_matrix @ delta), rtol=1e-12)


@pytest.mark.parametrize("minimizer", ["migrad", "levenberg-marquardt-jax", "levenberg-marquardt-scipy"])
def test_fit_fluctuations_match_exact_error_and_tau_int(minimizer):
    # Model plus chains as in Wolff eq. 71: y(t) = G(t) + c(t) (nu_shared + nu_t), fitted on part of the data
    tau_shared, tau_own, num_configurations = 4.0, 8.0, 16000
    c = 0.02 * np.exp(-TRUE_P[1] * T)
    rng = np.random.default_rng(0)
    nu_shared = ar1.generate_chains(np.array(tau_shared), num_configurations, rng)[:, None]
    nu_own = ar1.generate_chains(np.full(len(T), tau_own), num_configurations, rng)
    data = Variable.from_data(np.asarray(_jnp_model(T, TRUE_P)) + c * (nu_shared + nu_own),
                              Layout("test", np.arange(num_configurations)))
    # without jackknife replicates: no refits
    v = data.select_methods("gamma")
    fit_range = T[2:]
    weight_matrix = np.diag(1 / c[fit_range] ** 2)
    fit = v.least_squares_fit(_jnp_model, fit_range, TRUE_P, weight_matrix=weight_matrix,
                              minimizer=minimizer, tolerance=1e-8)
    result = fit.parameters.gamma_method()

    # exact values, leading order in 1/N: dp/dy = (J^T W J)^-1 J^T W at the true parameters
    J = np.stack([np.exp(-TRUE_P[1] * fit_range), -TRUE_P[0] * fit_range * np.exp(-TRUE_P[1] * fit_range)], axis=1)
    per_chain = np.linalg.solve(J.T @ weight_matrix @ J, J.T @ weight_matrix) * c[fit_range]
    v_shared, v_own = per_chain.sum(axis=1) ** 2, (per_chain ** 2).sum(axis=1)
    tau_int = (tau_shared * v_shared + tau_own * v_own) / (v_shared + v_own)
    error = np.sqrt(2 * (tau_shared * v_shared + tau_own * v_own) / num_configurations)
    assert np.all(np.abs(result.tau_int["test"] - tau_int) < 3 * result.error_tau_int["test"])
    assert np.all(np.abs(result.error - error) < 3 * result.error_of_error)


@pytest.mark.parametrize(("minimizer", "use_numba"), [
    ("migrad", False),
    ("migrad", True),
    ("levenberg-marquardt-jax", False),
    ("levenberg-marquardt-scipy", False),
    ("levenberg-marquardt-scipy", True),
])
def test_multi_variable_linear_fit_matches_gls(minimizer, use_numba):
    """Linear fit across two Variables on different ensembles matches p_hat = K z, Cov(p_hat) = K C K^T,
    and chi2_exp = dof at W = C^-1."""
    rng = np.random.default_rng(7)
    n1, n2, n_boot = 120, 90, 50
    y1 = Variable.from_data(1.0 + 0.1 * ar1.generate_chains(np.full(4, 1.5), n1, rng), Layout("ens1", np.arange(n1)),
                            bootstrap.generate_bootstrap_indices(n_boot, n1, rng))
    y2 = Variable.from_data(2.0 + 0.1 * ar1.generate_chains(np.full(3, 2.0), n2, rng), Layout("ens2", np.arange(n2)),
                            bootstrap.generate_bootstrap_indices(n_boot, n2, rng))

    X = rng.normal(size=(7, 2))
    C_jk = block_diag(y1.jackknife_covariance(), y2.jackknife_covariance())
    W = np.linalg.inv(C_jk)
    U = least_squares.weight_cholesky(W)
    K = np.linalg.solve(X.T @ W @ X, X.T @ W)

    numba_residual = njit(lambda p, a, b: U @ (X @ p - np.concatenate((a, b)))) if use_numba else None
    fit = least_squares.least_squares_fit(lambda p, a, b: U @ (X @ p - jnp.concatenate([a, b])),
                                          y1, y2, initial_parameters=[0.0, 0.0], minimizer=minimizer,
                                          numba_residual=numba_residual, tolerance=1e-8)

    z = np.concatenate([y1.central_value, y2.central_value])
    np.testing.assert_allclose(fit.parameters.central_value, K @ z, rtol=1e-6)
    np.testing.assert_allclose(fit.parameters.total_covariance("jackknife"), K @ C_jk @ K.T, rtol=1e-5, atol=1e-10)
    p_gls = Variable.derive(lambda a, b: jnp.asarray(K) @ jnp.concatenate([a, b]), y1, y2)
    for method in ("gamma", "bootstrap"):
        np.testing.assert_allclose(fit.parameters.total_covariance(method), p_gls.total_covariance(method),
                                   rtol=1e-5, atol=1e-10)
    np.testing.assert_allclose(fit.goodness_of_fit("jackknife").chi2_exp, fit.dof, rtol=1e-12)


@pytest.mark.parametrize(("model", "numba_model", "true_p", "initial_p", "fit_range"), [
    (models.cosh(32), numba_models.cosh(32), [1.4, 0.32], [1.1, 0.26], np.arange(3, 15)),
    (models.double_cosh(32), numba_models.double_cosh(32), [1.4, 0.30, 0.9, 0.75], [1.2, 0.27, 0.75, 0.68], np.arange(1, 15)),
])
def test_correlator_fits_agree_across_minimizers(model, numba_model, true_p, initial_p, fit_range):
    rng = np.random.default_rng(11)
    n_cfg, t = 80, np.arange(17)
    signal = np.asarray(model(t, np.asarray(true_p)))
    noise = 0.004 * signal * (0.5 * rng.standard_normal((n_cfg, 1)) + rng.standard_normal((n_cfg, len(t))))
    v = Variable.from_data(signal + noise, Layout("ens", np.arange(n_cfg)),
                           bootstrap.generate_bootstrap_indices(30, n_cfg, rng))
    W, _ = least_squares.inverse_covariance(v[fit_range].jackknife_covariance(), n_cfg)
    assert W is not None

    fit_migrad = v.least_squares_fit(model, fit_range, initial_p, weight_matrix=W, tolerance=1e-8)
    for minimizer, nb_model in (("levenberg-marquardt-jax", None),
                                ("levenberg-marquardt-scipy", None),
                                ("levenberg-marquardt-scipy", numba_model)):
        fit_lm = v.least_squares_fit(model, fit_range, initial_p, weight_matrix=W, minimizer=minimizer,
                                     numba_model=nb_model)
        np.testing.assert_allclose(fit_lm.chi2, fit_migrad.chi2, rtol=1e-6)
        for field in ("central_value", "replica_central_values", "fluctuations",
                      "jackknife_replicates", "bootstrap_replicates"):
            np.testing.assert_allclose(getattr(fit_lm.parameters, field), getattr(fit_migrad.parameters, field),
                                       rtol=1e-5, atol=1e-8)

