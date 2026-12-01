"""Tests for Bruno-Sommer residual Jacobian and expected chi^2."""
import jax.numpy as jnp
import numpy as np

from statpy.simulation import ar1
from statpy.statistics import gamma, least_squares

T = np.arange(8, dtype=float)
TRUE_P = np.array([1.5, 0.3])


def _jnp_model(t, p):
    return p[0] * jnp.exp(-p[1] * t)


def _model_jacobian(t, p):
    return np.stack([np.exp(-p[1] * t), -p[0] * t * np.exp(-p[1] * t)], axis=1)


def _random_spd(rng: np.random.Generator, n: int) -> np.ndarray:
    a = rng.normal(size=(n, n))
    return a @ a.T + np.eye(n)


def _bruno_sommer_matrix(W: np.ndarray, J: np.ndarray) -> np.ndarray:
    """Naive Bruno-Sommer W^(1/2) (I - P) W^(1/2) with symmetric W^(1/2) and P = W^(1/2) J (J^T W J)^-1 J^T W^(1/2)."""
    eigenvalues, eigenvectors = np.linalg.eigh(W)
    W_half = eigenvectors @ np.diag(np.sqrt(eigenvalues)) @ eigenvectors.T
    H = J.T @ W @ J
    P = W_half @ J @ np.linalg.solve(H, J.T @ W_half)
    return W_half @ (np.eye(len(W)) - P) @ W_half


def test_residual_jacobian_matches_bruno_sommer_matrix():
    """Cholesky + QR J_r matches the naive symmetric-W^(1/2) Bruno-Sommer matrix W^(1/2) (I - P) W^(1/2),
    and gives expected chi^2 = dof for a correlated fit (W = C^-1)."""
    rng = np.random.default_rng(0)
    n = len(T)
    W = _random_spd(rng, n)
    C = _random_spd(rng, n)
    residual = least_squares.weighted_residual(_jnp_model)
    y = np.asarray(_jnp_model(T, TRUE_P))

    J_r = least_squares.residual_jacobian(residual, TRUE_P, y, T, least_squares.weight_cholesky(W))
    expected = _bruno_sommer_matrix(W, _model_jacobian(T, TRUE_P))

    assert J_r.shape == (n, n)
    np.testing.assert_allclose(J_r.T @ J_r, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(least_squares.expected_chi2(C, J_r), np.trace(expected @ C), rtol=1e-12)

    # Correlated fit (W = C^-1) gives expected chi^2 == dof
    J_r_corr = least_squares.residual_jacobian(residual, TRUE_P, y, T, least_squares.weight_cholesky(np.linalg.inv(C)))
    np.testing.assert_allclose(least_squares.expected_chi2(C, J_r_corr), n - len(TRUE_P), rtol=1e-12)


def test_gamma_expected_chi2_matches_explicit_cross_covariance_trace():
    """Projected-residual trace equals the naive Bruno-Sommer trace Tr(W^(1/2) (I - P) W^(1/2) Gamma_y(t))
    at every lag, with identical window, tau_int and chi2_exp."""
    rng = np.random.default_rng(1)
    n = len(T)
    W = _random_spd(rng, n)
    residual = least_squares.weighted_residual(_jnp_model)
    y = np.asarray(_jnp_model(T, TRUE_P))
    J_r = least_squares.residual_jacobian(residual, TRUE_P, y, T, least_squares.weight_cholesky(W))
    bruno_sommer = _bruno_sommer_matrix(W, _model_jacobian(T, TRUE_P))

    # Two ensembles: ens1 has two replicas with a gap; ens2 has one replica and different S
    mixing = rng.normal(size=(n, n))
    tau1 = np.linspace(1.5, 4.0, n)
    tau2 = np.linspace(0.8, 3.0, n)
    f1 = np.concatenate([ar1.generate_chains(tau1, 300, rng), ar1.generate_chains(tau1, 250, rng)]) @ mixing.T
    f2 = ar1.generate_chains(tau2, 400, rng) @ mixing.T
    f1 -= f1.mean(axis=0)
    f2 -= f2.mean(axis=0)
    fluctuations = np.concatenate([f1, f2])

    times1 = np.concatenate([np.arange(0, 600, 2), np.delete(np.arange(0, 502, 2), 40)])
    replicas1 = np.concatenate([np.zeros(300, dtype=int), np.ones(250, dtype=int)])
    times2 = np.arange(400)
    replicas2 = np.zeros(400, dtype=int)

    ensembles = np.concatenate([np.full(len(f1), "ens1"), np.full(len(f2), "ens2")])
    times = np.concatenate([times1, times2])
    replicas = np.concatenate([replicas1, replicas2])
    S = {"ens1": 1.5, "ens2": 2.0}

    chi2_exp = least_squares.gamma_expected_chi2(fluctuations, J_r, ensembles, times, replicas, S=S)

    # Naive Bruno-Sommer trace using the full n x n lag cross-covariance Gamma_y(t)
    expected_chi2_exp = 0.0
    for name, f_e, t_e, r_e in [("ens1", f1, times1, replicas1), ("ens2", f2, times2, replicas2)]:
        N_e = len(f_e)
        g_full = gamma.cross_covariance(f_e[:, :, None], f_e[:, None, :], t_e, r_e)
        gamma_trace = np.array([np.trace(bruno_sommer @ g_t) for g_t in g_full])
        tau_ints = gamma.integrated_autocorrelation_times(gamma_trace)
        W_e = int(gamma.window(tau_ints, N_e, S[name]))
        expected_chi2_exp += float(gamma.variance(gamma_trace, tau_ints, np.array(W_e), N_e))

    np.testing.assert_allclose(chi2_exp, expected_chi2_exp, rtol=1e-12)
