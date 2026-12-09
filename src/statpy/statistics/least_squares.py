"""Least-squares fits minimized with Migrad (iminuit) or Levenberg-Marquardt (JAX or SciPy)."""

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
from scipy.optimize import least_squares as scipy_least_squares

from statpy import log
from statpy._plot import legend_above, style_axes
from statpy.statistics import bootstrap, gamma, jackknife
from statpy.statistics._levenberg_marquardt import levenberg_marquardt

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from statpy.variable import Variable


Model = Callable[[np.ndarray, np.ndarray], np.ndarray | jax.Array]
Residual = Callable[..., np.ndarray | jax.Array]
Minimizer = Literal["migrad", "levenberg-marquardt-jax", "levenberg-marquardt-scipy"]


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
    """Least-squares fit result: parameters as a Variable, chi^2 and degrees of freedom, and the residual and
    input variables."""
    parameters: Variable
    chi2: float
    dof: int
    residual: Residual
    variables: tuple[Variable, ...]

    def goodness_of_fit(self, method: Literal["gamma", "jackknife", "bootstrap"] = "gamma",
                        S: float | Mapping[str, float] = 1.5,
                        bin_size: int | Mapping[str, int] = 1) -> GoodnessOfFit:
        """Return the Bruno-Sommer expected chi^2, its Monte Carlo error, the chi^2 standard deviation, the generalized
        chi^2 p-value and the standard chi^2(dof) p-value, from the residual covariance of ``method`` ("gamma" at
        ``S``, "jackknife" at ``bin_size`` or "bootstrap", including external inputs)."""
        from statpy.variable import Variable

        if method not in ("gamma", "jackknife", "bootstrap"):
            raise ValueError(f"method must be gamma, jackknife or bootstrap, got {method!r}")
        central_values = [variable.central_value for variable in self.variables]
        residual_jacobians = projected_residual_jacobians(
            self.residual, self.parameters.central_value, *central_values)
        layout = self.parameters.layout
        if method == "gamma":
            fluctuations = Variable._field_on_merged_layout(self.variables, "fluctuations", layout)
            if fluctuations is None:
                raise ValueError("goodness_of_fit: variable has no fluctuations")
            residual_cov, error_chi2_exp = gamma_residual_covariance(
                fluctuations, residual_jacobians, layout.ensembles,
                layout.monte_carlo_times, layout.replicas, S)
        elif method == "jackknife":
            by_variable = [dict(zip(v.layout.ensemble_names, v._jackknife_replicates(bin_size)))
                           for v in self.variables]
            ensemble_replicates = []
            for name in layout.ensemble_names:
                num_bins = next(len(by_ens[name]) for by_ens in by_variable if name in by_ens)
                ensemble_replicates.append([
                    by_ens[name] if name in by_ens
                    else np.broadcast_to(v.central_value, (num_bins, *np.shape(v.central_value)))
                    for v, by_ens in zip(self.variables, by_variable)
                ])
            residual_cov, error_chi2_exp = jackknife_residual_covariance(ensemble_replicates, residual_jacobians)
        else:
            replicates = Variable._field_on_merged_layout(self.variables, "bootstrap_replicates", layout)
            if replicates is None:
                raise ValueError("goodness_of_fit: variable has no bootstrap replicates")
            residual_cov = bootstrap.covariance(gamma.project_fluctuations(residual_jacobians, replicates))
            error_chi2_exp = np.nan
        if method != "bootstrap":
            for name, external in Variable._derive_external_inputs(self.variables, residual_jacobians).items():
                if external.jacobian is None:
                    raise ValueError(f"variable has no Jacobian for the external input {name}")
                residual_cov = residual_cov + external.jacobian @ external.covariance @ external.jacobian.T
        return GoodnessOfFit(
            chi2_exp=expected_chi2(residual_cov),
            error_chi2_exp=error_chi2_exp,
            chi2_std=chi2_std(residual_cov),
            p_value=generalized_chi2_p_value(self.chi2, residual_cov),
            chi2_p_value=chi2_p_value(self.chi2, self.dof),
        )

    def _summary_header(self) -> dict[str, str]:
        n_par = np.size(self.parameters.central_value)
        n_res = self.dof + n_par
        return {"residuals": f"{n_res}; {n_par} parameter{'s' if n_par != 1 else ''}"}

    def summarize(self, gamma_S: float | Mapping[str, float] = 1.5, jackknife_bin_size: int | Mapping[str, int] = 1,
                  components: Mapping[str, int | tuple[int, ...]] | Iterable[int | tuple[int, ...]] | None = None, *,
                  method: Literal["gamma", "jackknife", "bootstrap"] | None = None) -> None:
        """Print the fit size, Bruno-Sommer chi^2/chi2_exp and p-value, and standard chi^2/dof and p-value, then
        ``parameters.summarize(gamma_S, jackknife_bin_size, components, method=method)``."""
        fit_method = method if method is not None else next(iter(self.parameters.total_error_methods), None)
        fields = self._summary_header()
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


@dataclass(frozen=True)
class ModelFit(LeastSquaresFit):
    """1-D model fit result: a ``LeastSquaresFit`` with the model, fit range, weight matrix and data."""
    model: Model
    fit_range: np.ndarray
    weight_matrix: np.ndarray
    data: Variable

    def _summary_header(self) -> dict[str, str]:
        intervals = np.split(self.fit_range, np.flatnonzero(np.diff(self.fit_range) != 1) + 1)
        ranges = ", ".join(str(iv[0]) if len(iv) == 1 else f"{iv[0]}..{iv[-1]}" for iv in intervals)
        n_pts, n_par = len(self.fit_range), np.size(self.parameters.central_value)
        return {"fit range": f"{ranges} ({n_pts} point{'s' if n_pts != 1 else ''}); "
                             f"{n_par} parameter{'s' if n_par != 1 else ''}"}

    def plot(self, ax: Axes, error: Literal["gamma", "jackknife", "bootstrap"] = "gamma",
             plot_range: ArrayLike | None = None) -> Axes:
        """Plot the data at the indices ``plot_range`` (default all) with ``error`` bars into ``ax``, and the fitted
        model with its ``error`` band on the part of the fit range inside ``plot_range``."""
        from statpy.variable import Variable

        indices = np.arange(len(self.data.central_value)) if plot_range is None else np.asarray(plot_range)
        points = ax.errorbar(indices, self.data.central_value[indices], np.sqrt(self.data.total_variance(error))[indices],
                             fmt="o", markersize=5, markeredgecolor="white", markeredgewidth=0.6, elinewidth=1,
                             capsize=3, zorder=3, label=f"data ({error})")
        color = points[0].get_color()
        prediction = Variable.derive(lambda parameters: self.model(self.fit_range, parameters), self.parameters)
        in_plot = np.isin(self.fit_range, indices)
        x, y, band = self.fit_range[in_plot], prediction.central_value[in_plot], np.sqrt(prediction.total_variance(error))[in_plot]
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


# ---------------------------------------------------------------------------
# Least-squares fit
# ---------------------------------------------------------------------------

def least_squares_fit(residual: Residual, *variables: Variable, initial_parameters: ArrayLike,
                      numba_residual: Residual | None = None, minimizer: Minimizer = "migrad",
                      tolerance: float | None = None, max_calls: int | None = None) -> LeastSquaresFit:
    """Least-squares fit of the 1-D jnp function ``r = residual(parameters, *xs)``, minimizing ``r @ r`` at the
    central values of ``variables`` and refitting each replica and replicate from the central parameters.

    ``numba_residual`` replaces ``residual`` in ``"migrad"`` and ``"levenberg-marquardt-scipy"`` fits (bind fixed
    arrays with ``functools.partial`` to reuse compiled code). ``minimizer`` selects ``"migrad"``
    (``migrad_minimize``), ``"levenberg-marquardt-jax"`` (``levenberg_marquardt_jax_minimize``, mapped with
    ``jax.lax.map`` on CPU and ``jax.vmap`` on GPU) or ``"levenberg-marquardt-scipy"``
    (``levenberg_marquardt_scipy_minimize``). Fluctuations and external inputs are propagated with ``residual``.
    """
    from statpy.variable import Variable

    if not variables:
        raise ValueError("least_squares_fit: needs at least one Variable")
    initial_parameters = np.asarray(initial_parameters, dtype=float)
    if initial_parameters.ndim != 1:
        raise ValueError(f"least_squares_fit: initial_parameters must be 1-D, got {initial_parameters.ndim}-D")
    central_values = [variable.central_value for variable in variables]
    initial_residual = np.asarray(residual(initial_parameters, *central_values))
    if initial_residual.ndim != 1:
        raise ValueError(f"least_squares_fit: residual must be 1-D, got {initial_residual.ndim}-D")
    dof = len(initial_residual) - len(initial_parameters)
    if dof <= 0:
        raise ValueError(f"least_squares_fit: {len(initial_residual)} residuals for "
                         f"{len(initial_parameters)} parameters, dof = {dof}")

    minimizers: dict[str, Callable[..., np.ndarray | jax.Array]] = {
        "migrad": migrad_minimize,
        "levenberg-marquardt-scipy": levenberg_marquardt_scipy_minimize,
        "levenberg-marquardt-jax": levenberg_marquardt_jax_minimize,
    }
    if minimizer not in minimizers:
        raise ValueError('least_squares_fit: minimizer must be "migrad", "levenberg-marquardt-jax" or '
                         f'"levenberg-marquardt-scipy", got {minimizer!r}')
    if minimizer == "levenberg-marquardt-jax" and numba_residual is not None:
        raise ValueError('least_squares_fit: numba_residual cannot be used with minimizer="levenberg-marquardt-jax"')

    fit_residual = _as_jax_callable(residual) if numba_residual is None else numba_residual
    minimize = minimizers[minimizer]
    parameters = np.asarray(minimize(fit_residual, *central_values, initial_parameters=initial_parameters,
                                     tolerance=tolerance, max_calls=max_calls), dtype=float)
    final_residual = np.asarray(fit_residual(parameters, *central_values), dtype=float)
    chi2_value = float(final_residual @ final_residual)
    if not np.isfinite(chi2_value):
        raise ConvergenceError(f"least_squares_fit: non-finite chi^2 = {chi2_value}")

    need_jacobians = all(v.fluctuations is not None for v in variables) or any(v.external_inputs for v in variables)
    # () instead of None so derive still warns when only some inputs have fluctuations
    jacobians = parameter_jacobians(residual, parameters, *central_values) if need_jacobians else ()
    batch_size = "loop"
    if minimizer == "levenberg-marquardt-jax":
        batch_size = 1 if jax.default_backend() == "cpu" else "all"
    # Flat Partial so _jax_map caches on minimize and the residual kernel instead of a nested wrapper's identity.
    refit = jax.tree_util.Partial(minimize, fit_residual, initial_parameters=parameters,
                                  tolerance=tolerance, max_calls=max_calls)
    fitted = Variable.derive(refit, *variables, jacobians=jacobians, batch_size=batch_size, central_value=parameters)
    if any(r is not None and not np.isfinite(r).all() for r in (
            fitted.replica_central_values, fitted.jackknife_replicates, fitted.bootstrap_replicates)):
        raise ConvergenceError("Levenberg-Marquardt did not converge")

    return LeastSquaresFit(fitted, chi2_value, dof, residual, variables)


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


def weighted_residual(model: Model, x: ArrayLike, *, weight_matrix: ArrayLike) -> Residual:
    """Return ``residual(parameters, y) = weight_cholesky @ (model(x, parameters) - y)``,
    compiled with numba for a numba ``model``."""
    return functools.partial(_weighted_kernel(model), np.asarray(x), weight_cholesky(weight_matrix))


# One kernel per model, compiled once: weighted_residual binds x and weight_chol as arguments via partial.
@functools.cache
def _weighted_kernel(model: Model) -> Residual:
    def kernel(x: np.ndarray, weight_chol: np.ndarray, parameters: np.ndarray,
               y: np.ndarray) -> np.ndarray | jax.Array:
        return weight_chol @ (model(x, parameters) - y)
    return njit(kernel) if isinstance(model, CPUDispatcher) else kernel


# ---------------------------------------------------------------------------
# Minimization
# ---------------------------------------------------------------------------

# --- Residual adapters ---
# The helpers below take weighted_residual's partial apart and use the kernel inside it.

def _is_numba(residual: Residual) -> bool:
    func = residual.func if isinstance(residual, functools.partial) else residual
    return isinstance(func, CPUDispatcher)


def _as_jax_callable(func: Residual) -> jax.tree_util.Partial:
    """Convert ``func`` (or ``functools.partial``) to ``jax.tree_util.Partial``: ``@jax.jit`` caches on the
    underlying function and passes any bound arrays dynamically without differentiating them."""
    if isinstance(func, jax.tree_util.Partial):
        return func
    if isinstance(func, functools.partial):
        return jax.tree_util.Partial(func.func, *func.args, **func.keywords)
    return jax.tree_util.Partial(func)


# --- Migrad ---

def migrad_minimize(residual: Residual, *args: np.ndarray, initial_parameters: ArrayLike,
                    tolerance: float | None = None, max_calls: int | None = None) -> np.ndarray:
    """Return the parameters minimizing ``r @ r`` for ``r = residual(parameters, *args)`` with Migrad, starting from
    ``initial_parameters`` (``tolerance`` defaults to ``1e-4``; a numba ``residual`` uses Migrad's finite-difference
    gradient, otherwise ``jax.grad``)."""
    p0 = np.asarray(initial_parameters, dtype=float)
    jax_residual = None if _is_numba(residual) else _as_jax_callable(residual)
    chi2_fn = _numba_chi2(residual) if jax_residual is None else functools.partial(_chi2, jax_residual)
    grad = None if jax_residual is None else (lambda p: _chi2_gradient(jax_residual, p, *args))
    minuit = Minuit(lambda p: float(chi2_fn(p, *args)), p0, grad=grad)  # pyrefly: ignore[bad-argument-type]  # iminuit types fcn with float arguments only
    minuit.tol = 1e-4 if tolerance is None else tolerance
    minuit.migrad(ncall=max_calls)
    if not minuit.valid:
        raise ConvergenceError("Migrad did not converge")
    parameters = np.array(minuit.values)
    if not np.isfinite(parameters).all():
        raise ConvergenceError(f"Migrad produced non-finite parameters: {parameters}")
    return parameters


def _numba_chi2(residual: Residual) -> Callable[..., np.ndarray | jax.Array]:
    """Return ``r @ r`` as one numba function; numba cannot call a partial, so unwrap it,
    compile on the kernel and rebind the arrays."""
    if isinstance(residual, functools.partial):
        return functools.partial(_numba_chi2_kernel(residual.func), *residual.args, **residual.keywords)
    return _numba_chi2_kernel(residual)


# Cache keyed on the kernel, not the per-fit partial: compiles once per model; bounded so per-fit closures do not pile up.
@functools.lru_cache(maxsize=128)
def _numba_chi2_kernel(func: Residual) -> Callable[..., np.ndarray | jax.Array]:
    @njit
    def residual_chi2(*args: np.ndarray) -> np.ndarray | jax.Array:
        r = func(*args)
        return r @ r
    return residual_chi2


@jax.jit
def _chi2(residual: jax.tree_util.Partial, parameters: np.ndarray, *args: np.ndarray) -> jax.Array:
    """``r @ r`` for a JAX-pytree ``residual``, compiled once per underlying function and array shapes."""
    r = residual(parameters, *args)
    return r @ r


@jax.jit
def _chi2_gradient(residual: jax.tree_util.Partial, parameters: np.ndarray, *args: np.ndarray) -> jax.Array:
    """``d(r @ r)/dp`` for a JAX-pytree ``residual``, compiled once per underlying function and array shapes."""
    return jax.grad(lambda p, *xs: _chi2(residual, p, *xs))(parameters, *args)


# --- SciPy Levenberg-Marquardt ---

def levenberg_marquardt_scipy_minimize(residual: Residual, *args: np.ndarray, initial_parameters: ArrayLike,
                                       tolerance: float | None = None, max_calls: int | None = None) -> np.ndarray:
    """Return the parameters minimizing ``r @ r`` for ``r = residual(parameters, *args)`` with SciPy Levenberg-Marquardt,
    starting from ``initial_parameters`` (``tolerance`` sets ``ftol = xtol = gtol``, default ``1e-8``; ``max_calls``
    defaults to ``100 * len(initial_parameters)``; a numba ``residual`` uses ``"2-point"`` finite-difference Jacobians,
    otherwise ``jax.jacfwd``)."""
    p0 = np.asarray(initial_parameters, dtype=float)
    tol = 1e-8 if tolerance is None else tolerance
    calls = 100 * len(p0) if max_calls is None else max_calls
    jax_residual = None if _is_numba(residual) else _as_jax_callable(residual)
    res_fn = residual if jax_residual is None else functools.partial(_residual, jax_residual)
    jac = ("2-point" if jax_residual is None
           else (lambda p, *xs: np.asarray(_residual_jacobian(jax_residual, p, *xs), dtype=float)))
    result = scipy_least_squares(
        lambda p, *xs: np.asarray(res_fn(p, *xs), dtype=float), p0, jac=jac,
        method="lm", ftol=tol, xtol=tol, gtol=tol, max_nfev=calls, x_scale="jac", args=args,
    )
    parameters = np.asarray(result.x, dtype=float)
    if not result.success or not np.isfinite(parameters).all() or not np.isfinite(result.optimality):
        raise ConvergenceError("Levenberg-Marquardt did not converge")
    return parameters


@jax.jit
def _residual(residual: jax.tree_util.Partial, parameters: np.ndarray, *args: np.ndarray) -> jax.Array:
    """``residual(parameters, *args)`` for a JAX-pytree ``residual``, compiled once per underlying function and array
    shapes."""
    return jnp.asarray(residual(parameters, *args))


@jax.jit
def _residual_jacobian(residual: jax.tree_util.Partial, parameters: np.ndarray, *args: np.ndarray) -> jax.Array:
    """``d residual / dp`` for a JAX-pytree ``residual``, compiled once per underlying function and array shapes."""
    return jax.jacfwd(residual)(parameters, *args)


# --- JAX Levenberg-Marquardt ---

def levenberg_marquardt_jax_minimize(residual: Residual, *args: np.ndarray | jax.Array, initial_parameters: ArrayLike,
                                     tolerance: float | None = None, max_calls: int | None = None) -> jax.Array:
    """Return the parameters minimizing ``r @ r`` for ``r = residual(parameters, *args)`` with JAX Levenberg-Marquardt,
    starting from ``initial_parameters`` (``tolerance`` sets ``ftol = xtol = gtol``, default ``1e-8``; ``max_calls``
    defaults to ``100 * len(initial_parameters)``; under tracing non-converged solves return ``NaN``)."""
    p0 = jnp.asarray(initial_parameters, dtype=float)
    tol = 1e-8 if tolerance is None else tolerance
    calls = 100 * len(p0) if max_calls is None else max_calls
    parameters = _levenberg_marquardt(_as_jax_callable(residual), p0, tol, calls, *args)
    if not isinstance(parameters, jax.core.Tracer) and not np.isfinite(parameters).all():
        raise ConvergenceError("Levenberg-Marquardt did not converge")
    return parameters


@jax.jit
def _levenberg_marquardt(residual: jax.tree_util.Partial, initial_parameters: jax.Array, tolerance: float,
                         max_calls: int, *args: np.ndarray | jax.Array) -> jax.Array:
    """Levenberg-Marquardt solve for a JAX-pytree ``residual`` (``NaN`` if not converged), compiled once per
    underlying function and array shapes."""
    result = levenberg_marquardt(lambda p: residual(p, *args), initial_parameters,
                                 ftol=tolerance, xtol=tolerance, gtol=tolerance, max_nfev=max_calls)
    return jnp.where(result.success, result.x, jnp.nan)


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


@jax.jit
def _residual_derivatives(residual: jax.tree_util.Partial, parameters: np.ndarray,
                          *args: np.ndarray) -> tuple[jax.Array, tuple[jax.Array, ...]]:
    """Return d residual / dp, shape (residuals, parameters), and per input k after ``parameters``
    d residual / dx_k, shape (residuals,) + x_k.shape, compiled once per residual function and input shapes."""
    derivatives = jax.jacrev(residual, argnums=tuple(range(1 + len(args))))(parameters, *args)
    return derivatives[0], derivatives[1:]


def projected_residual_jacobians(residual: Residual, parameters: np.ndarray, *args: np.ndarray) -> list[np.ndarray]:
    """Return ``Q_perp^T (d residual / dx_k)``, shape (dof,) + arg.shape, for each argument after ``parameters``:
    how the ``dof`` orthogonal residual modes at the best fit ``parameters`` change when the inputs fluctuate, at zero
    residual (dropping ``r * d^2 r / dp^2``).

    Computed from complete QR ``d residual / dp = [Q_parallel, Q_perp] R``. For ``weighted_residual`` (``U^T U = W``),
    ``J_r^T J_r = U^T (I - P) U = W - W J (J^T W J)^-1 J^T W`` (Bruno-Sommer arXiv:2209.14188).
    """
    parameter_jacobian, data_jacobians = _residual_derivatives(_as_jax_callable(residual), parameters, *args)
    j_p = np.asarray(parameter_jacobian)
    q, _ = np.linalg.qr(j_p, mode="complete")
    q_perp_T = q[:, j_p.shape[1]:].T
    return [np.tensordot(q_perp_T, np.asarray(j_d), axes=1) for j_d in data_jacobians]


def gamma_residual_covariance(fluctuations: Sequence[np.ndarray], residual_jacobians: Sequence[np.ndarray],
                              ensembles: NDArray[np.str_], monte_carlo_times: NDArray[np.integer],
                              replicas: NDArray[np.integer],
                              S: float | Mapping[str, float] = 1.5) -> tuple[np.ndarray, float]:
    """Return ``(covariance, error_chi2_exp)`` for the projected residuals
    ``gamma.project_fluctuations(residual_jacobians, fluctuations)``: the ``(dof, dof)`` gamma-method covariance
    summed over ensembles (using one 1D trace window ``W_e`` per ensemble), and the error
    ``sqrt(sum_e 2 (2 W_e + 1) / N_e * Tr(C_e^2))`` of ``chi2_exp = Tr(covariance)`` (Bruno-Sommer arXiv:2209.14188).
    ``residual_jacobians`` is from ``projected_residual_jacobians``."""
    projected = gamma.project_fluctuations(residual_jacobians, fluctuations)
    dof = projected.shape[1]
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


def jackknife_residual_covariance(ensemble_replicates: Sequence[Sequence[np.ndarray]],
                                  residual_jacobians: Sequence[np.ndarray]) -> tuple[np.ndarray, float]:
    """Return ``(covariance, error_chi2_exp)`` for the per-ensemble projected jackknife replicates
    ``gamma.project_fluctuations(residual_jacobians, replicates_e)``: the ``(dof, dof)`` jackknife covariance summed
    over ensembles, and the error ``sqrt(sum_e 2 / N_{B,e} * Tr(C_e^2))`` of ``chi2_exp = Tr(covariance)``
    (Bruno-Sommer arXiv:2209.14188, eq. D.7). ``residual_jacobians`` is from ``projected_residual_jacobians``."""
    dof = residual_jacobians[0].shape[0]
    covariance = np.zeros((dof, dof))
    variance_chi2_exp = 0.0
    for replicates_e in ensemble_replicates:
        projected_e = gamma.project_fluctuations(residual_jacobians, replicates_e)
        c_e = jackknife.covariance(projected_e)
        covariance += c_e
        variance_chi2_exp += 2.0 / len(projected_e) * float(np.sum(c_e ** 2))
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

@jax.jit
def _chi2_second_derivatives(residual: jax.tree_util.Partial, parameters: np.ndarray,
                             *args: np.ndarray) -> tuple[jax.Array, tuple[jax.Array, ...]]:
    """Return d^2 chi2 / dp^2, shape (parameters, parameters), and per input k after ``parameters``
    d^2 chi2 / dp dx_k, shape (parameters,) + x_k.shape, compiled once per residual function and input shapes."""
    def residual_chi2(p: np.ndarray, *xs: np.ndarray) -> np.ndarray | jax.Array:
        r = residual(p, *xs)
        return r @ r
    hessian = jax.hessian(residual_chi2)(parameters, *args)
    mixed_derivatives = jax.jacrev(jax.grad(residual_chi2), argnums=tuple(range(1, 1 + len(args))))(parameters, *args)
    return hessian, mixed_derivatives


def _invert_hessian(hessian: jax.Array) -> jax.Array:
    """Return the inverse of ``hessian``, raising if it is not positive definite and warning if ill-conditioned."""
    diagonal = jnp.diag(hessian)
    if jnp.any(diagonal <= 0):
        raise HessianNotPositiveDefiniteError(
            f"parameter_jacobians: chi^2 Hessian has a non-positive diagonal: {diagonal}")
    scaling = jnp.diag(1 / jnp.sqrt(diagonal))
    eigenvalues, eigenvectors = jnp.linalg.eigh(scaling @ hessian @ scaling)  # unit diagonal
    if eigenvalues[0] <= 0:
        raise HessianNotPositiveDefiniteError(
            f"parameter_jacobians: chi^2 Hessian has a non-positive eigenvalue: {eigenvalues}")
    condition_number = eigenvalues[-1] / eigenvalues[0]
    relative_error = condition_number * jnp.finfo(jnp.float64).eps  # error bound of the solve
    if relative_error > 1e-8:
        warnings.warn(f"parameter_jacobians: ill-conditioned chi^2 Hessian (condition number {condition_number:.1e}); "
                      f"Jacobians accurate to fewer than 8 digits (relative error about {relative_error:.0e})",
                      stacklevel=3)
    return scaling @ eigenvectors @ jnp.diag(1 / eigenvalues) @ eigenvectors.T @ scaling


def parameter_jacobians(residual: Residual, parameters: np.ndarray, *args: np.ndarray) -> list[np.ndarray]:
    """Return the Jacobian of the fitted ``parameters`` with respect to each argument after ``parameters``,
    shape (parameters,) + arg.shape, at the chi^2 minimum ``parameters``; ``residual`` must be traceable by JAX.

    Raises ``HessianNotPositiveDefiniteError`` if the chi^2 Hessian is not positive definite; warns if it is
    ill-conditioned.
    """
    hessian, mixed_derivatives = _chi2_second_derivatives(_as_jax_callable(residual), parameters, *args)
    inverse_hessian = _invert_hessian(hessian)
    return [np.asarray(jnp.tensordot(-inverse_hessian, mixed_derivative, axes=1)) for mixed_derivative in mixed_derivatives]


def model_prediction_variance(t: float, parameters: np.ndarray, covariance: np.ndarray,
                              gradient: Callable[[float, np.ndarray], np.ndarray]) -> float:
    """Return the model prediction variance from its parameter gradient and covariance."""
    g = gradient(t, parameters)
    return float(g @ covariance @ g)
