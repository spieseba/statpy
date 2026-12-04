"""Least-squares fits minimized with Migrad (iminuit)."""

import functools
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import jax
import jax.numpy as jnp
import numpy as np
from iminuit import Minuit
from numba import njit
from numba.core.registry import CPUDispatcher
from numpy.typing import ArrayLike, NDArray
from scipy import stats
from scipy.integrate import quad
from scipy.linalg import cho_factor, cho_solve, cholesky

from statpy import log
from statpy._plot import legend_above, style_axes
from statpy.statistics import bootstrap, gamma, jackknife

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from statpy.variable import Variable


Model = Callable[[np.ndarray, np.ndarray], np.ndarray | jax.Array]
Residual = Callable[..., np.ndarray | jax.Array]


class ConvergenceError(Exception):
    pass


class HessianNotPositiveDefiniteError(Exception):
    """The chi^2 Hessian is not positive definite: the parameters are not at a strict minimum."""


@dataclass(frozen=True)
class GoodnessOfFit:
    """Bruno-Sommer expected chi^2 (arXiv:2209.14188), its Monte Carlo error (``NaN`` for bootstrap), the standard
    deviation ``chi2_std`` of the chi^2 distribution, generalized chi^2 p-value and standard chi^2(dof) p-value."""
    chi2_exp: float
    error_chi2_exp: float
    chi2_std: float
    p_value: float
    chi2_p_value: float


@dataclass(frozen=True)
class LeastSquaresFit:
    """Least-squares fit result: parameters as a Variable, chi^2 and degrees of freedom, and the model, fit range,
    weight matrix and data."""
    parameters: Variable
    chi2: float
    dof: int
    model: Model
    fit_range: np.ndarray
    weight_matrix: np.ndarray
    data: Variable

    def goodness_of_fit(self, method: Literal["gamma", "jackknife", "bootstrap"] = "gamma",
                        S: float | Mapping[str, float] = 1.5,
                        bin_size: int | Mapping[str, int] = 1) -> GoodnessOfFit:
        """Return the Bruno-Sommer expected chi^2, its Monte Carlo error, the chi^2 standard deviation, the generalized
        chi^2 p-value and the standard chi^2(dof) p-value, from the residual covariance of ``method`` ("gamma" at
        ``S``, "jackknife" at ``bin_size`` or "bootstrap", including external inputs)."""
        if method not in ("gamma", "jackknife", "bootstrap"):
            raise ValueError(f"method must be gamma, jackknife or bootstrap, got {method!r}")
        residual_jac = projected_residual_jacobian(
            weighted_residual(self.model), self.parameters.central_value, self.data.central_value[self.fit_range],
            self.fit_range, weight_cholesky(self.weight_matrix))
        if method == "gamma":
            if self.data.fluctuations is None:
                raise ValueError("goodness_of_fit: variable has no fluctuations")
            layout = self.data.layout
            residual_cov, error_chi2_exp = gamma_residual_covariance(
                self.data.fluctuations[:, self.fit_range], residual_jac, layout.ensembles,
                layout.monte_carlo_times, layout.replicas, S)
        elif method == "jackknife":
            replicates = [rep[:, self.fit_range] for rep in self.data._jackknife_replicates(bin_size)]
            residual_cov, error_chi2_exp = jackknife_residual_covariance(replicates, residual_jac)
        else:
            if self.data.bootstrap_replicates is None:
                raise ValueError("goodness_of_fit: variable has no bootstrap replicates")
            residual_cov = bootstrap.covariance(self.data.bootstrap_replicates[:, self.fit_range] @ residual_jac.T)
            error_chi2_exp = np.nan
        if method != "bootstrap" and self.data.external_inputs:
            grid = np.ix_(self.fit_range, self.fit_range)
            residual_cov = residual_cov + residual_jac @ self.data.external_covariance()[grid] @ residual_jac.T
        return GoodnessOfFit(
            chi2_exp=expected_chi2(residual_cov),
            error_chi2_exp=error_chi2_exp,
            chi2_std=chi2_std(residual_cov),
            p_value=generalized_chi2_p_value(self.chi2, residual_cov),
            chi2_p_value=chi2_p_value(self.chi2, self.dof),
        )

    def summarize(self, gamma_S: float | Mapping[str, float] = 1.5, jackknife_bin_size: int | Mapping[str, int] = 1,
                  components: Mapping[str, int | tuple[int, ...]] | Iterable[int | tuple[int, ...]] | None = None, *,
                  method: Literal["gamma", "jackknife", "bootstrap"] | None = None) -> None:
        """Print the fit range, Bruno-Sommer chi^2/chi2_exp and p-value, and standard chi^2/dof and p-value, then
        ``parameters.summarize(gamma_S, jackknife_bin_size, components, method=method)``."""
        fit_method = method if method is not None else next(iter(self.data.total_error_methods), None)
        intervals = np.split(self.fit_range, np.flatnonzero(np.diff(self.fit_range) != 1) + 1)
        ranges = ", ".join(str(iv[0]) if len(iv) == 1 else f"{iv[0]}..{iv[-1]}" for iv in intervals)
        n_pts, n_par = len(self.fit_range), np.size(self.parameters.central_value)
        fields = {"fit range": f"{ranges} ({n_pts} point{'s' if n_pts != 1 else ''}); "
                               f"{n_par} parameter{'s' if n_par != 1 else ''}"}
        if fit_method is not None:
            gof = self.goodness_of_fit(fit_method, S=gamma_S, bin_size=jackknife_bin_size)
            exp_text = (log.format_paren(gof.chi2_exp, gof.error_chi2_exp)
                        if np.isfinite(gof.error_chi2_exp) and gof.error_chi2_exp > 0 else f"{gof.chi2_exp:.3g}")
            ratio = f" = {self.chi2 / gof.chi2_exp:.3g}" if gof.chi2_exp > 0 else ""
            p_text = f", p = {gof.p_value:.2f}" if np.isfinite(gof.p_value) else ""
            fields["chi2/chi2_exp"] = f"{self.chi2:.3g}/{exp_text}{ratio}{p_text} ({fit_method})"
        fields["chi2/dof"] = (f"{self.chi2:.3g}/{self.dof} = {self.chi2 / self.dof:.3g}, "
                              f"p = {chi2_p_value(self.chi2, self.dof):.2f}")
        log.print_fields(fields)
        self.parameters.summarize(gamma_S, jackknife_bin_size, components, method=method)

    def plot(self, ax: Axes, error: Literal["gamma", "jackknife", "bootstrap"] = "gamma",
             plot_range: ArrayLike | None = None) -> Axes:
        """Plot the data at the indices ``plot_range`` (default all) with ``error`` bars into ``ax``, and the fitted
        model with its ``error`` band on the part of the fit range inside ``plot_range``."""
        indices = np.arange(len(self.data.central_value)) if plot_range is None else np.asarray(plot_range)
        points = ax.errorbar(indices, self.data.central_value[indices], _variable_error(self.data, error)[indices], fmt="o",
                             markersize=5, markeredgecolor="white", markeredgewidth=0.6, elinewidth=1, capsize=3, zorder=3,
                             label=f"data ({error})")
        color = points[0].get_color()
        prediction = self.parameters.derive(lambda parameters: self.model(self.fit_range, parameters), self.parameters)
        in_plot = np.isin(self.fit_range, indices)
        x, y, band = self.fit_range[in_plot], prediction.central_value[in_plot], _variable_error(prediction, error)[in_plot]
        # NaN at jumps of the fit range, so the line and band break there
        jumps = np.flatnonzero(np.diff(x) > np.diff(self.fit_range).min()) + 1
        x, y, band = (np.insert(values, jumps, np.nan) for values in (x.astype(float), y, band))
        ax.plot(x, y, color=color, linewidth=1.2, label=f"fit ({error})")
        ax.fill_between(x, y - band, y + band, color=color, alpha=0.3, linewidth=0, label=f"fit ({error})")
        # One legend entry per label; the fit symbol shows line and band together
        entries = {}
        for handle, label in zip(*ax.get_legend_handles_labels(), strict=True):
            entries.setdefault(label, []).append(handle)
        legend_above(ax, [tuple(handles) for handles in entries.values()], list(entries), ncols=2)
        ax.set(xlabel="$x$", ylabel="$y$")
        style_axes(ax)
        return ax


def _variable_error(variable: Variable, error: str) -> np.ndarray:
    """Return the ``"gamma"``, ``"jackknife"`` or ``"bootstrap"`` error of ``variable``; raises ``ValueError`` if absent."""
    return np.sqrt(variable.total_variance(error))


# ---------------------------------------------------------------------------
# Weight matrix
# ---------------------------------------------------------------------------

def inverse_covariance(cov: np.ndarray, num_samples: int) -> tuple[np.ndarray | None, str | None]:
    """Return ``(inverse, None)``, or ``(None, reason)`` if ``cov`` is not invertible."""
    if len(cov) >= num_samples:
        return None, f"singular: {len(cov)} points from {num_samples} samples"
    sigma = np.sqrt(np.diag(cov))
    if not np.all(np.isfinite(sigma) & (sigma > 0)):
        return None, "not positive definite: non-positive or non-finite variance"
    scale = np.outer(sigma, sigma)
    try:
        cholesky_cov = cho_factor(cov / scale, lower=True)
    except np.linalg.LinAlgError:
        return None, "not positive definite"
    return cho_solve(cholesky_cov, np.eye(len(cov))) / scale, None


def weight_cholesky(weight_matrix: ArrayLike) -> np.ndarray:
    """Return upper-triangular Cholesky matrix ``U`` with ``U.T @ U = weight_matrix``, so
    ``(U @ r) @ (U @ r) = r @ weight_matrix @ r``."""
    matrix = np.asarray(weight_matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"weight_cholesky: weight_matrix must be square, got shape {matrix.shape}")
    diagonal = np.diag(matrix)
    if not np.all(np.isfinite(matrix)) or not np.all(diagonal > 0):
        raise ValueError("weight_cholesky: weight_matrix must be finite with a positive diagonal")
    scale = np.sqrt(diagonal)
    normalized = matrix / np.outer(scale, scale)
    if np.max(np.abs(normalized - normalized.T), initial=0.0) > 1e-10:
        raise ValueError("weight_cholesky: weight_matrix must be symmetric")
    try:
        return cholesky(0.5 * (normalized + normalized.T), lower=False, check_finite=False) * scale
    except np.linalg.LinAlgError:
        raise ValueError("weight_cholesky: weight_matrix must be positive definite") from None


# ---------------------------------------------------------------------------
# Minimization
# ---------------------------------------------------------------------------

@functools.cache
def weighted_residual(model: Model) -> Residual:
    """Return ``residual(parameters, y, x, weight_cholesky) = weight_cholesky @ (model(x, parameters) - y)``,
    compiled with numba for a numba ``model``."""
    def residual(parameters: np.ndarray, y: np.ndarray, x: np.ndarray,
                 weight_cholesky: np.ndarray) -> np.ndarray | jax.Array:
        return weight_cholesky @ (model(x, parameters) - y)
    return njit(residual) if isinstance(model, CPUDispatcher) else residual


@functools.cache
def chi2(residual: Residual) -> Callable[..., np.ndarray | jax.Array]:
    """Return ``chi2(parameters, *args) = r @ r`` with ``r = residual(parameters, *args)``; compiled with numba for
    a numba ``residual``, otherwise with ``jax.jit``."""
    def residual_chi2(parameters: np.ndarray, *args: np.ndarray) -> np.ndarray | jax.Array:
        r = residual(parameters, *args)
        return r @ r
    return njit(residual_chi2) if isinstance(residual, CPUDispatcher) else jax.jit(residual_chi2)


@jax.jit(static_argnums=0)
def chi2_gradient(residual: Residual, parameters: np.ndarray, *args: np.ndarray) -> jax.Array:
    """Return d chi2 / dp, shape (parameters,), compiled once per residual function and input shapes."""
    return jax.grad(chi2(residual))(parameters, *args)


def minimize(objective: Callable[[np.ndarray, np.ndarray], float], y: np.ndarray, initial_parameters: np.ndarray, *,
             tolerance: float | None, max_calls: int | None, objective_gradient: Callable[[np.ndarray, np.ndarray], np.ndarray | jax.Array] | None) -> np.ndarray:
    """Return the parameters minimizing ``objective(y, parameters)`` with Migrad, starting from
    ``initial_parameters``."""
    grad = (lambda parameters: objective_gradient(y, parameters)) if objective_gradient is not None else None
    minuit = Minuit(lambda parameters: objective(y, parameters), initial_parameters, grad=grad)  # pyrefly: ignore[bad-argument-type]  # iminuit types fcn with float arguments only
    minuit.tol = tolerance
    minuit.migrad(ncall=max_calls)
    if not minuit.valid:
        raise ConvergenceError("Migrad did not converge")
    parameters = np.array(minuit.values)
    if not np.isfinite(parameters).all():
        raise ConvergenceError(f"Migrad produced non-finite parameters: {parameters}")
    return parameters


def fit_replicates(objective: Callable[[np.ndarray, np.ndarray], float], replicates: np.ndarray,
                   initial_parameters: np.ndarray, *, tolerance: float | None, max_calls: int | None,
                   objective_gradient: Callable[[np.ndarray, np.ndarray], np.ndarray | jax.Array] | None) -> np.ndarray:
    """Return the parameters minimizing ``objective`` for each replicate, each fit starting from ``initial_parameters``."""
    fitted = [minimize(objective, y, initial_parameters, tolerance=tolerance, max_calls=max_calls,
                       objective_gradient=objective_gradient) for y in replicates]
    return np.array(fitted).reshape(len(replicates), len(initial_parameters))


# ---------------------------------------------------------------------------
# Fit quality
# ---------------------------------------------------------------------------

def chi2_p_value(chi2_value: float, dof: int) -> float:
    """Return the standard chi^2 upper-tail probability for ``chi2_value`` with ``dof`` degrees of freedom.

    Asymptotically valid when the weight matrix equals the inverse data covariance; for general weight matrices
    use ``generalized_chi2_p_value``.
    """
    return float(stats.chi2.sf(chi2_value, dof))


def aic(chi2_value: float, dof: int, num_parameters: int) -> float:
    """Return chi2 - dof + num_parameters, following arXiv:2211.03744."""
    return chi2_value - dof + num_parameters


@jax.jit(static_argnums=0)
def _residual_derivatives(residual: Residual, parameters: np.ndarray,
                          *args: np.ndarray) -> tuple[jax.Array, jax.Array]:
    """Return partial derivatives d residual / dp, shape (residuals, parameters), and d residual / dy, shape
    (residuals, data points), compiled once per residual function and input shapes."""
    return jax.jacfwd(residual, argnums=(0, 1))(parameters, *args)


def projected_residual_jacobian(residual: Residual, parameters: np.ndarray, *args: np.ndarray) -> np.ndarray:
    """Return ``Q_perp^T (d residual / dy)`` (shape: dof, data points) at ``parameters``: how the ``dof``
    orthogonal residual modes at the best fit change when the data ``y`` (``args[0]``) fluctuate, at zero residual
    (dropping ``r * d^2 r / dp^2``).

    Computed from complete QR ``d residual / dp = [Q_parallel, Q_perp] R``. For ``weighted_residual`` (``U^T U = W``),
    ``J_r^T J_r = U^T (I - P) U = W - W J (J^T W J)^-1 J^T W`` (Bruno-Sommer arXiv:2209.14188).
    """
    parameter_jac, data_jac = _residual_derivatives(residual, parameters, *args)
    j_p = np.asarray(parameter_jac)
    q, _ = np.linalg.qr(j_p, mode="complete")
    return q[:, j_p.shape[1]:].T @ np.asarray(data_jac)


def gamma_residual_covariance(fluctuations: np.ndarray, residual_jac: np.ndarray, ensembles: NDArray[np.str_],
                              monte_carlo_times: NDArray[np.integer], replicas: NDArray[np.integer],
                              S: float | Mapping[str, float] = 1.5) -> tuple[np.ndarray, float]:
    """Return ``(covariance, error_chi2_exp)`` for the projected residuals ``fluctuations @ residual_jac.T``:
    the ``(dof, dof)`` gamma-method covariance summed over ensembles (using one 1D trace window ``W_e`` per
    ensemble), and the error ``sqrt(sum_e 2 (2 W_e + 1) / N_e * Tr(C_e^2))`` of ``chi2_exp = Tr(covariance)``
    (Bruno-Sommer arXiv:2209.14188). ``residual_jac`` is from ``projected_residual_jacobian``."""
    projected = fluctuations @ residual_jac.T
    dof = residual_jac.shape[0]
    covariance = np.zeros((dof, dof))
    variance_chi2_exp = 0.0
    if dof == 0:
        return covariance, 0.0
    for name in np.unique(ensembles).tolist():
        rows = ensembles == name
        num_configurations = int(np.sum(rows))
        proj_e = projected[rows]
        times_e, replicas_e = monte_carlo_times[rows], replicas[rows]
        gamma_trace = np.sum(gamma.autocovariance(proj_e, times_e, replicas_e), axis=1)
        if gamma_trace[0] == 0:
            continue
        tau_ints = gamma.integrated_autocorrelation_times(gamma_trace)
        W = int(gamma.window(tau_ints, num_configurations, S.get(name, 1.5) if isinstance(S, Mapping) else S))
        c_e = gamma.covariance(proj_e, times_e, replicas_e, W)
        covariance += c_e
        variance_chi2_exp += 2 * (2 * W + 1) / num_configurations * float(np.sum(c_e ** 2))
    return covariance, float(np.sqrt(variance_chi2_exp))


def jackknife_residual_covariance(ensemble_replicates: Sequence[np.ndarray],
                                  residual_jac: np.ndarray) -> tuple[np.ndarray, float]:
    """Return ``(covariance, error_chi2_exp)`` for the projected jackknife replicates ``replicates_e @ residual_jac.T``:
    the ``(dof, dof)`` jackknife covariance summed over ensembles, and the error
    ``sqrt(sum_e 2 / N_{B,e} * Tr(C_e^2))`` of ``chi2_exp = Tr(covariance)`` (Bruno-Sommer arXiv:2209.14188, eq. D.7).
    ``residual_jac`` is from ``projected_residual_jacobian``."""
    dof = residual_jac.shape[0]
    covariance = np.zeros((dof, dof))
    variance_chi2_exp = 0.0
    for replicates_e in ensemble_replicates:
        c_e = jackknife.covariance(replicates_e @ residual_jac.T)
        covariance += c_e
        variance_chi2_exp += 2.0 / len(replicates_e) * float(np.sum(c_e ** 2))
    return covariance, float(np.sqrt(variance_chi2_exp))


def _check_residual_covariance(residual_cov: ArrayLike, caller: str) -> np.ndarray:
    """Return symmetrized square 2-D finite ``residual_cov``, raising ``ValueError`` if invalid."""
    cov = np.asarray(residual_cov, dtype=float)
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1] or not np.all(np.isfinite(cov)):
        raise ValueError(f"{caller}: residual_cov must be a finite square 2-D array, got shape {cov.shape}")
    scale = float(np.max(np.abs(cov), initial=0.0))
    if scale > 0.0 and float(np.max(np.abs(cov - cov.T))) > 1e-10 * scale:
        raise ValueError(f"{caller}: residual_cov must be symmetric")
    return 0.5 * (cov + cov.T)


def expected_chi2(residual_cov: ArrayLike) -> float:
    """Return the Bruno-Sommer expected chi^2 ``Tr(residual_cov)`` (arXiv:2209.14188)."""
    return float(np.trace(_check_residual_covariance(residual_cov, "expected_chi2")))


def chi2_std(residual_cov: ArrayLike) -> float:
    """Return the standard deviation ``sqrt(2 Tr(residual_cov^2))`` of the Bruno-Sommer chi^2 distribution
    (arXiv:2209.14188, eq. 2.19)."""
    cov = _check_residual_covariance(residual_cov, "chi2_std")
    return float(np.sqrt(2.0 * np.sum(cov ** 2)))


def generalized_chi2_p_value(chi2_value: float, residual_cov: ArrayLike) -> float:
    """Return the probability of ``sum_k lam_k Z_k^2 >= chi2_value`` for independent standard normals ``Z_k``
    and eigenvalues ``lam_k`` of ``residual_cov``, using the integral (Imhof, Biometrika 48 (1961) 419-426):

    ``1/2 + (1/pi) * int_0^inf sin(theta(u)) / (u * rho(u)) du``, with
    ``theta(u) = (1/2) (sum_k arctan(lam_k u) - chi2_value u)`` and ``rho(u) = prod_k (1 + lam_k^2 u^2)^(1/4)``.

    Drops eigenvalues at or below ``1e-12 * max(lam)`` (finite-window noise); returns ``NaN`` if ``residual_cov``
    is empty or has no positive eigenvalues.
    """
    eig_rtol = 1e-12
    if not np.isfinite(chi2_value) or chi2_value < 0:
        raise ValueError(f"generalized_chi2_p_value: chi2_value must be finite and non-negative, got {chi2_value}")
    cov = _check_residual_covariance(residual_cov, "generalized_chi2_p_value")
    lam = np.linalg.eigvalsh(cov)

    max_lam = float(np.max(lam, initial=0.0))
    if max_lam <= 0.0:
        return np.nan
    if chi2_value == 0:
        return 1.0
    lam = lam[lam > eig_rtol * max_lam]

    # Equal eigenvalues (e.g. correlated fit): exact scaled chi^2
    if np.allclose(lam, lam[0], rtol=eig_rtol, atol=0.0):
        return float(stats.chi2.sf(chi2_value / np.mean(lam), len(lam)))

    # Substitute v = scale * u so the integrand width is O(1)
    scale = float(np.linalg.norm(lam))
    integral = _imhof_integral(lam / scale, 0.5 * chi2_value / scale)
    return float(np.clip(0.5 + integral / np.pi, 0.0, 1.0))


def _imhof_integral(lam: np.ndarray, w: float) -> float:
    """Return int_0^inf amp(u) sin(phi(u) - w u) du, phi = sum_k arctan(lam_k u) / 2, amp = 1 / (u rho(u))."""
    quad_tol = 1e-12

    def phase_amp(u: float) -> tuple[float, float]:
        lu = lam * u
        phi = 0.5 * float(np.sum(np.arctan(lu)))
        amp = float(np.exp(-0.25 * np.sum(np.log1p(lu * lu))) / u)
        return phi, amp

    def integrand(u: float) -> float:
        phi, amp = phase_amp(u)
        return float(np.sin(phi - w * u) * amp)

    def head_quad(f: Callable[[float], float], a: float, b: float) -> float:
        return float(quad(f, a, b, epsabs=quad_tol, epsrel=quad_tol)[0])

    def tail_quad(trig: Callable[[float], float], weight: Literal["cos", "sin"]) -> float:
        def f(u: float) -> float:
            phi, amp = phase_amp(u)
            return float(trig(phi) * amp)
        return float(quad(f, u0, np.inf, weight=weight, wvar=w, epsabs=quad_tol, limlst=200)[0])

    # Head [0, u0], one half-period, no oscillation; integrate in s = log(u) above u = 1
    u0 = np.pi / w
    head = head_quad(integrand, 0.0, min(u0, 1.0))
    if u0 > 1.0:
        head += head_quad(lambda s: float(np.exp(s)) * integrand(float(np.exp(s))), 0.0, np.log(u0))

    # Tail [u0, inf) by Fourier quadrature: sin(phi - w u) = sin(phi) cos(w u) - cos(phi) sin(w u)
    return head + tail_quad(np.sin, "cos") - tail_quad(np.cos, "sin")


# ---------------------------------------------------------------------------
# Error propagation
# ---------------------------------------------------------------------------

@jax.jit(static_argnums=0)
def _chi2_second_derivatives(residual: Residual, parameters: np.ndarray,
                             *args: np.ndarray) -> tuple[jax.Array, jax.Array]:
    """Return d^2 chi2 / dp^2, shape (parameters, parameters), and d^2 chi2 / dp dy, shape (parameters, data points),
    compiled once per residual function and input shapes."""
    chi2_function = chi2(residual)
    hessian = jax.hessian(chi2_function)(parameters, *args)
    mixed_derivatives = jax.jacfwd(jax.grad(chi2_function), argnums=1)(parameters, *args)
    return hessian, mixed_derivatives


def parameter_jacobian(residual: Residual, parameters: np.ndarray, *args: np.ndarray) -> np.ndarray:
    """Return the Jacobian of the fitted ``parameters`` with respect to the first argument after ``parameters``, shape
    (parameters, data points), at the chi^2 minimum ``parameters``; ``residual`` must be traceable by JAX.

    Raises ``HessianNotPositiveDefiniteError`` if the chi^2 Hessian is not positive definite; warns if it is
    ill-conditioned.
    """
    hessian, mixed_derivatives = _chi2_second_derivatives(residual, parameters, *args)
    diagonal = jnp.diag(hessian)
    if jnp.any(diagonal <= 0):
        raise HessianNotPositiveDefiniteError(f"parameter_jacobian: chi^2 Hessian has a non-positive diagonal: {diagonal}")
    scaling = jnp.diag(1 / jnp.sqrt(diagonal))
    eigenvalues, eigenvectors = jnp.linalg.eigh(scaling @ hessian @ scaling)  # unit diagonal
    if eigenvalues[0] <= 0:
        raise HessianNotPositiveDefiniteError(f"parameter_jacobian: chi^2 Hessian has a non-positive eigenvalue: {eigenvalues}")
    condition_number = eigenvalues[-1] / eigenvalues[0]
    relative_error = condition_number * jnp.finfo(jnp.float64).eps  # error bound of the solve
    if relative_error > 1e-8:
        warnings.warn(f"parameter_jacobian: ill-conditioned chi^2 Hessian (condition number {condition_number:.1e}); "
                      f"Jacobian accurate to fewer than 8 digits (relative error about {relative_error:.0e})",
                      stacklevel=2)
    inverse_hessian = scaling @ eigenvectors @ jnp.diag(1 / eigenvalues) @ eigenvectors.T @ scaling
    return np.asarray(-inverse_hessian @ mixed_derivatives)


def model_prediction_variance(t: float, parameters: np.ndarray, covariance: np.ndarray,
                              gradient: Callable[[float, np.ndarray], np.ndarray]) -> float:
    """Return the model prediction variance from its parameter gradient and covariance."""
    g = gradient(t, parameters)
    return float(g @ covariance @ g)
