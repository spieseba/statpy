"""Tests for Bruno-Sommer residual Jacobian, expected chi^2 and generalized chi^2 p-value."""
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import stats

from statpy.simulation import ar1
from statpy.statistics import bootstrap, gamma, least_squares
from statpy.variable import Layout, Variable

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
    residual = least_squares.weighted_residual(_jnp_model, T, weight_matrix=W)
    y = np.asarray(_jnp_model(T, TRUE_P))

    (J_r,) = least_squares.projected_residual_jacobians(residual, TRUE_P, y)
    expected = _bruno_sommer_matrix(W, _model_jacobian(T, TRUE_P))

    dof = n - len(TRUE_P)
    assert J_r.shape == (dof, n)
    np.testing.assert_allclose(J_r.T @ J_r, expected, rtol=1e-12, atol=1e-12)
    mc_matrix = expected @ C
    np.testing.assert_allclose(least_squares.expected_chi2(J_r @ C @ J_r.T), np.trace(mc_matrix), rtol=1e-12)
    np.testing.assert_allclose(least_squares.chi2_std(J_r @ C @ J_r.T),
                               np.sqrt(2.0 * np.trace(mc_matrix @ mc_matrix)), rtol=1e-12)

    # Correlated fit (W = C^-1) gives projected covariance I_dof (trace == dof, std == sqrt(2 dof))
    residual_corr = least_squares.weighted_residual(_jnp_model, T, weight_matrix=np.linalg.inv(C))
    (J_r_corr,) = least_squares.projected_residual_jacobians(residual_corr, TRUE_P, y)
    np.testing.assert_allclose(J_r_corr @ C @ J_r_corr.T, np.eye(dof), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(least_squares.chi2_std(J_r_corr @ C @ J_r_corr.T), np.sqrt(2.0 * dof), rtol=1e-12)


def test_gamma_residual_covariance_matches_explicit_cross_covariance():
    """Projected residual covariance matches the naive full-space Bruno-Sommer cross-covariance in trace,
    non-zero eigenvalues and error_chi2_exp across multiple ensembles, replicas and gaps."""
    rng = np.random.default_rng(1)
    n = len(T)
    W = _random_spd(rng, n)
    residual = least_squares.weighted_residual(_jnp_model, T, weight_matrix=W)
    y = np.asarray(_jnp_model(T, TRUE_P))
    (J_r,) = least_squares.projected_residual_jacobians(residual, TRUE_P, y)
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

    cov, error_chi2_exp = least_squares.gamma_residual_covariance([fluctuations], [J_r], ensembles, times, replicas,
                                                                  S=S)

    # Naive Bruno-Sommer covariance using the full n x n lag cross-covariance Gamma_y(t)
    expected_chi2_exp = 0.0
    expected_var_chi2_exp = 0.0
    C_y_total = np.zeros((n, n))
    for name, f_e, t_e, r_e in [("ens1", f1, times1, replicas1), ("ens2", f2, times2, replicas2)]:
        N_e = len(f_e)
        g_full = gamma.cross_covariance(f_e[:, :, None], f_e[:, None, :], t_e, r_e)
        gamma_trace = np.array([np.trace(bruno_sommer @ g_t) for g_t in g_full])
        tau_ints = gamma.integrated_autocorrelation_times(gamma_trace)
        W_e = int(gamma.window(tau_ints, N_e, S[name]))
        expected_chi2_exp += float(gamma.variance(gamma_trace, tau_ints, np.array(W_e), N_e))
        pos = np.sum(g_full[1:W_e + 1], axis=0)
        C_y_e = (1 + (2 * W_e + 1) / N_e) / N_e * (g_full[0] + pos + pos.T)
        C_y_total += C_y_e
        bc_e = bruno_sommer @ C_y_e
        expected_var_chi2_exp += 2 * (2 * W_e + 1) / N_e * float(np.trace(bc_e @ bc_e))

    np.testing.assert_allclose(cov, cov.T, atol=1e-14)
    np.testing.assert_allclose(np.trace(cov), expected_chi2_exp, rtol=1e-12)
    np.testing.assert_allclose(error_chi2_exp, np.sqrt(expected_var_chi2_exp), rtol=1e-12)

    full_evals = np.linalg.eigvals(bruno_sommer @ C_y_total)
    np.testing.assert_allclose(full_evals.imag, 0.0, atol=1e-12)
    order = np.argsort(np.abs(full_evals.real))
    np.testing.assert_allclose(full_evals.real[order[:len(TRUE_P)]], 0.0, atol=1e-12)
    np.testing.assert_allclose(np.linalg.eigvalsh(cov), np.sort(full_evals.real[order[len(TRUE_P):]]), rtol=1e-12)


def test_gamma_residual_covariance_matches_gamma_error_analysis_for_dof_one():
    """For dof = 1, gamma_residual_covariance matches gamma.error_analysis across multiple ensembles:
    cov[0, 0] == error^2 and error_chi2_exp == 2 * error * error_of_error."""
    rng = np.random.default_rng(2)
    t = T[:3]  # 3 points, 2 parameters -> dof = 1
    W = _random_spd(rng, len(t))
    residual = least_squares.weighted_residual(_jnp_model, t, weight_matrix=W)
    y = np.asarray(_jnp_model(t, TRUE_P))
    (J_r,) = least_squares.projected_residual_jacobians(residual, TRUE_P, y)
    assert J_r.shape == (1, len(t))

    f1 = ar1.generate_chains(np.array([2.0, 3.0, 1.5]), 400, rng)
    f2 = ar1.generate_chains(np.array([1.0, 2.5, 4.0]), 300, rng)
    f1 -= f1.mean(axis=0)
    f2 -= f2.mean(axis=0)
    fluctuations = np.concatenate([f1, f2])
    ensembles = np.concatenate([np.full(len(f1), "ens1"), np.full(len(f2), "ens2")])
    times = np.concatenate([np.arange(len(f1)), np.arange(len(f2))])
    replicas = np.zeros(len(fluctuations), dtype=int)

    cov, error_chi2_exp = least_squares.gamma_residual_covariance([fluctuations], [J_r], ensembles, times, replicas)
    ref = gamma.error_analysis((fluctuations @ J_r.T)[:, 0], ensembles, times, replicas, S=1.5)

    assert cov.shape == (1, 1)
    np.testing.assert_allclose(cov[0, 0], float(ref.error) ** 2, rtol=1e-12)
    np.testing.assert_allclose(error_chi2_exp, 2 * float(ref.error) * float(ref.error_of_error), rtol=1e-12)


@pytest.mark.filterwarnings("error")
def test_expected_chi2_and_generalized_chi2_p_value_equal_eigenvalues():
    """On a rotated covariance Q diag(lam) Q^T, expected_chi2 sums all eigenvalues (including negative noise)
    while generalized_chi2_p_value drops non-positive/noise modes and matches stats.chi2.sf for equal modes."""
    np.testing.assert_allclose(least_squares.generalized_chi2_p_value(2.4, [[1.5]]), stats.chi2.sf(2.4 / 1.5, 1), rtol=1e-12)
    lam_equal = np.array([2.0, 2.0 + 1e-15, 2.0 - 1e-15, 0.0, -1e-3, 1e-14])
    # Orthogonal rotation gives non-zero off-diagonal entries with the same eigenvalues lam_equal
    q, _ = np.linalg.qr(np.random.default_rng(11).normal(size=(len(lam_equal), len(lam_equal))))
    cov = q @ np.diag(lam_equal) @ q.T
    # expected_chi2 and chi2_std keep all modes on rotated covariance Q diag(lam) Q^T
    np.testing.assert_allclose(least_squares.expected_chi2(cov), np.sum(lam_equal), rtol=1e-12)
    np.testing.assert_allclose(least_squares.chi2_std(cov), np.sqrt(2.0 * np.sum(lam_equal ** 2)), rtol=1e-12)
    # generalized_chi2_p_value drops <= 1e-12 * max(lam), leaving the three lam = 2.0 modes
    np.testing.assert_allclose(least_squares.generalized_chi2_p_value(7.0, cov), stats.chi2.sf(7.0 / 2.0, 3), rtol=1e-12)


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize(("lam_pos", "xs"), [
    (np.geomspace(0.05, 5.0, 12), [4.0, 10.0, 14.0, 27.0, 46.0]),  # 12 modes spanning 2 decades
    (np.array([1.0, 0.01]), [0.01, 0.5, 2.5, 7.0]),                # slow-decaying m = 2 with 100:1 ratio
])
def test_generalized_chi2_p_value_matches_monte_carlo(lam_pos, xs):
    """Imhof p-value matches high-statistics Monte Carlo tail frequencies (with negative and roundoff noise
    eigenvalues dropped) and is invariant under rescaling."""
    rng = np.random.default_rng(3)
    cov = np.diag(np.concatenate([lam_pos, [-0.02, 1e-14]]))  # finite-window / roundoff noise dropped
    num_samples = 1_000_000
    samples = rng.standard_normal((num_samples, len(lam_pos))) ** 2 @ lam_pos
    for x in xs:
        p = least_squares.generalized_chi2_p_value(x, cov)
        empirical = float(np.mean(samples >= x))
        # 3 sigma of the binomial standard error sqrt(p (1 - p) / N) on the MC tail fraction
        sigma = np.sqrt(p * (1.0 - p) / num_samples)
        assert abs(empirical - p) < 3 * sigma
    for scale in [1e-10, 1e10]:
        np.testing.assert_allclose(
            least_squares.generalized_chi2_p_value(xs[1] * scale, cov * scale),
            least_squares.generalized_chi2_p_value(xs[1], cov),
            rtol=1e-12,
        )


@pytest.mark.filterwarnings("error")
def test_generalized_chi2_p_value_edge_cases():
    """Boundary values (chi2 = 0, tiny chi2, empty/non-positive residual_cov, extreme tail) and invalid inputs."""
    cov4 = np.diag([1.0, 2.0, 3.0, 4.0])
    assert least_squares.expected_chi2(np.zeros((0, 0))) == 0.0
    assert least_squares.chi2_std(np.zeros((0, 0))) == 0.0
    assert least_squares.generalized_chi2_p_value(0.0, np.diag([1.0, 2.0])) == 1.0
    # Tiny chi2 > 0 gives u0 = pi / w >> 1, exercising the s = log(u) head quadrature (quad_tol = 1e-12)
    np.testing.assert_allclose(least_squares.generalized_chi2_p_value(1e-8, cov4), 1.0, atol=1e-11)
    assert np.isnan(least_squares.generalized_chi2_p_value(1.0, np.zeros((0, 0))))
    assert np.isnan(least_squares.generalized_chi2_p_value(0.0, np.zeros((0, 0))))
    assert np.isnan(least_squares.generalized_chi2_p_value(1.0, np.diag([-1.0, 0.0])))
    assert 0.0 <= least_squares.generalized_chi2_p_value(200.0, cov4) < 1e-9

    for bad_chi2 in [-0.1, np.nan, np.inf]:
        with pytest.raises(ValueError):
            least_squares.generalized_chi2_p_value(bad_chi2, np.diag([1.0, 2.0]))
    for bad_cov in [[1.0, 2.0], np.ones((2, 3)), [[1.0, 0.5], [0.0, 1.0]], np.diag([1.0, np.nan]), np.diag([1.0, np.inf])]:
        with pytest.raises(ValueError):
            least_squares.expected_chi2(bad_cov)
        with pytest.raises(ValueError):
            least_squares.chi2_std(bad_cov)
        with pytest.raises(ValueError):
            least_squares.generalized_chi2_p_value(1.0, bad_cov)


def test_goodness_of_fit():
    """Correlated weights W = C^-1 give chi2_exp = dof, chi2_std = sqrt(2 dof) and p_value = chi2_p_value; multi-ensemble
    jackknife error_chi2_exp matches Bruno-Sommer eq. D.7; external inputs enter chi2_exp and chi2_std, not error_chi2_exp."""
    rng = np.random.default_rng(4)
    fit_range = np.arange(2, len(T))
    dof = len(fit_range) - len(TRUE_P)
    grid = np.ix_(fit_range, fit_range)
    n_cfg1, n_cfg2 = 120, 80
    obs1 = np.asarray(_jnp_model(T, TRUE_P)) + 0.01 * ar1.generate_chains(np.full(len(T), 1.5), n_cfg1, rng)
    obs2 = 0.01 * ar1.generate_chains(np.full(len(T), 2.0), n_cfg2, rng)
    mc1 = Variable.from_data(obs1, Layout("ens1", np.arange(n_cfg1)),
                             bootstrap.generate_bootstrap_indices(60, n_cfg1, rng))
    mc2 = Variable.from_data(obs2, Layout("ens2", np.arange(n_cfg2)),
                             bootstrap.generate_bootstrap_indices(60, n_cfg2, rng))

    # W = C^-1 projects the data covariance onto I_dof, so chi2_exp == dof, chi2_std == sqrt(2 dof), p_value == chi2_p_value
    for method, bin_size in (("jackknife", 4), ("bootstrap", 1)):
        W_corr = np.linalg.inv(mc1.total_covariance(method, bin_size=bin_size)[grid])
        fit_corr = mc1.least_squares_fit(_jnp_model, fit_range, TRUE_P, weight_matrix=W_corr, tolerance=1e-8)
        gof = fit_corr.goodness_of_fit(method, bin_size=bin_size)
        np.testing.assert_allclose(gof.chi2_exp, dof, rtol=1e-12)
        np.testing.assert_allclose(gof.chi2_std, np.sqrt(2.0 * dof), rtol=1e-12)
        np.testing.assert_allclose(gof.p_value, gof.chi2_p_value, rtol=1e-12)
        if method == "jackknife":
            np.testing.assert_allclose(gof.error_chi2_exp, np.sqrt(2.0 * dof / (n_cfg1 // bin_size)), rtol=1e-12)
        else:
            assert np.isnan(gof.error_chi2_exp)

    # Multi-ensemble + external input: C_ext enters chi2_exp and chi2_std, while error_chi2_exp sums per-ensemble MC terms only
    C_ext = 1e-4 * _random_spd(rng, len(T))
    ext_mean = 0.05 * rng.normal(size=len(T))
    W = _random_spd(rng, len(fit_range))
    bin_sizes = {"ens1": 4, "ens2": 2}
    fit_ext = Variable.derive(lambda d1, d2, e: d1 + d2 + e, mc1, mc2,
                              Variable.from_external("ext", ext_mean, C_ext, num_bootstraps=60)).least_squares_fit(
        _jnp_model, fit_range, TRUE_P, weight_matrix=W, tolerance=1e-8)
    fit_const = Variable.derive(lambda d1, d2: d1 + d2 + ext_mean, mc1, mc2).least_squares_fit(
        _jnp_model, fit_range, TRUE_P, weight_matrix=W, tolerance=1e-8)
    bruno_sommer = _bruno_sommer_matrix(W, _model_jacobian(fit_range, fit_ext.parameters.central_value))
    c_jk1 = mc1.jackknife_covariance(bin_sizes["ens1"])[grid]
    c_jk2 = mc2.jackknife_covariance(bin_sizes["ens2"])[grid]
    expected_jk_var = (2.0 / (n_cfg1 // bin_sizes["ens1"]) * np.trace((bruno_sommer @ c_jk1) @ (bruno_sommer @ c_jk1))
                       + 2.0 / (n_cfg2 // bin_sizes["ens2"]) * np.trace((bruno_sommer @ c_jk2) @ (bruno_sommer @ c_jk2)))
    c_tot_jk = c_jk1 + c_jk2 + C_ext[grid]
    gof_jk_ext = fit_ext.goodness_of_fit("jackknife", bin_size=bin_sizes)
    np.testing.assert_allclose(gof_jk_ext.error_chi2_exp, np.sqrt(expected_jk_var), rtol=1e-12)
    np.testing.assert_allclose(gof_jk_ext.chi2_std,
                               np.sqrt(2.0 * np.trace((bruno_sommer @ c_tot_jk) @ (bruno_sommer @ c_tot_jk))), rtol=1e-12)

    ext_trace = float(np.trace(bruno_sommer @ C_ext[grid]))
    for method in ("gamma", "jackknife"):
        gof_ext = fit_ext.goodness_of_fit(method, bin_size=bin_sizes)
        gof_const = fit_const.goodness_of_fit(method, bin_size=bin_sizes)
        np.testing.assert_allclose(gof_ext.chi2_exp - gof_const.chi2_exp, ext_trace, rtol=1e-12)
        np.testing.assert_allclose(gof_ext.error_chi2_exp, gof_const.error_chi2_exp, rtol=1e-12)
