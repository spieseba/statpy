"""Pure-JAX port of MINPACK ``lmder`` / ``lmpar`` (Moré, Garbow & Hillstrom, 1980)."""

from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax.scipy.linalg import qr_multiply, solve_triangular
from jax.typing import ArrayLike


class LevenbergMarquardtResult(NamedTuple):
    """Result of ``levenberg_marquardt``, using ``scipy.optimize.least_squares`` status codes."""

    x: jax.Array
    fun: jax.Array
    cost: jax.Array
    status: jax.Array
    success: jax.Array
    nfev: jax.Array
    njev: jax.Array


class _HebdenState(NamedTuple):
    x: jax.Array
    par: jax.Array
    fp: jax.Array
    parl: jax.Array
    paru: jax.Array
    it: jax.Array
    done: jax.Array


class _State(NamedTuple):
    x: jax.Array
    fvec: jax.Array
    fnorm: jax.Array
    diag: jax.Array
    xnorm: jax.Array
    delta: jax.Array
    par: jax.Array
    iter_num: jax.Array
    nfev: jax.Array
    njev: jax.Array
    status: jax.Array
    done: jax.Array


def _enorm(x: jax.Array) -> jax.Array:
    """Overflow-safe Euclidean norm along axis 0 (scalar for 1-D, column norms for 2-D)."""
    abs_x = jnp.abs(x)
    scale_keep = jnp.max(abs_x, axis=0, keepdims=True)
    positive = (scale_keep > 0) & jnp.isfinite(scale_keep)
    scaled = jnp.where(positive, abs_x / jnp.where(positive, scale_keep, 1.0), 0.0)
    scale = jnp.squeeze(scale_keep, axis=0)
    norm = scale * jnp.sqrt(jnp.sum(scaled * scaled, axis=0))
    return jnp.where(jnp.isfinite(scale), norm, scale)


def _tri_solve(mat: jax.Array, rhs: jax.Array, active_mask: jax.Array, *, trans: int = 0) -> jax.Array:
    """Solve upper-triangular ``mat @ w = rhs`` (or ``mat.T`` if ``trans=1``) on ``active_mask`` pivots."""
    idx = jnp.arange(mat.shape[0])
    safe_mat = jnp.where(active_mask[:, None] & active_mask[None, :], mat, 0.0)
    safe_mat = safe_mat.at[idx, idx].set(jnp.where(active_mask, jnp.diag(mat), 1.0))
    sol = solve_triangular(safe_mat, jnp.where(active_mask, rhs, 0.0), lower=False, trans=trans)
    return jnp.where(active_mask, sol, 0.0)


def _hebden_quotient(fp: jax.Array, safe_delta: jax.Array, safe_temp: jax.Array) -> jax.Array:
    """Compute ``((fp / delta) / temp) / temp`` without XLA folding the denominator to ``delta * temp**2``."""
    q1 = lax.optimization_barrier(fp / safe_delta)
    return lax.optimization_barrier(q1 / safe_temp) / safe_temp


def _lmpar(
    r_sq: jax.Array,
    ipvt: jax.Array,
    diag: jax.Array,
    qtb: jax.Array,
    delta: jax.Array,
    par: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Return ``(step, par)`` from MINPACK ``lmpar`` for trust-region radius ``delta``."""
    n = r_sq.shape[0]
    dtype = r_sq.dtype
    dwarf = jnp.finfo(dtype).tiny
    fmax = jnp.finfo(dtype).max
    idx_n = jnp.arange(n, dtype=jnp.int32)
    nsing = jnp.min(jnp.where(jnp.diag(r_sq) == 0, idx_n, jnp.int32(n)))
    full_rank = nsing == n

    wa1_gn = _tri_solve(r_sq, qtb, idx_n < nsing)
    x_gn = jnp.zeros_like(wa1_gn).at[ipvt].set(wa1_gn)
    wa2_gn = diag * x_gn
    dxnorm = _enorm(wa2_gn)
    fp0 = dxnorm - delta
    gn_accept = fp0 <= 0.1 * delta

    nz_dx = (dxnorm > 0) & jnp.isfinite(dxnorm)
    d_perm = diag[ipvt]
    wa1_l0 = jnp.where(full_rank & nz_dx, d_perm * (wa2_gn[ipvt] / jnp.where(nz_dx, dxnorm, 1.0)), 0.0)
    temp_l = _enorm(_tri_solve(r_sq, wa1_l0, jnp.full(n, full_rank), trans=1))
    safe_delta = jnp.where(delta > 0, delta, 1.0)
    valid_l = full_rank & (delta > 0) & (temp_l > 0)
    parl0 = jnp.where(valid_l, jnp.minimum(_hebden_quotient(fp0, safe_delta, jnp.where(temp_l > 0, temp_l, 1.0)), fmax), 0.0)

    rt_qtb = r_sq.T @ qtb
    nz_dp = d_perm != 0
    gnorm = _enorm(jnp.where(nz_dp, rt_qtb / jnp.where(nz_dp, d_perm, 1.0), 0.0))
    paru_raw = jnp.where(delta > 0, jnp.minimum(gnorm / safe_delta, fmax), 0.0)
    min_d = jnp.minimum(delta, jnp.asarray(0.1, dtype=dtype))
    paru0 = jnp.where(paru_raw == 0, jnp.minimum(dwarf / jnp.where(min_d > 0, min_d, 0.1), fmax), paru_raw)

    par0 = jnp.minimum(jnp.maximum(par, parl0), paru0)
    par0 = jnp.where(par0 == 0, jnp.where(nz_dx, jnp.minimum(gnorm / jnp.where(nz_dx, dxnorm, 1.0), fmax), dwarf), par0)
    par_init = jnp.where(gn_accept, jnp.zeros((), dtype=dtype), par0)
    qtb_padded = jnp.concatenate([qtb, jnp.zeros_like(qtb)])

    def hebden_body(state: _HebdenState) -> _HebdenState:
        it_new = state.it + jnp.int32(1)
        par_eval = jnp.where(state.par == 0, jnp.maximum(dwarf, 0.001 * state.paru), state.par)
        aug = jnp.vstack([r_sq, jnp.diag(jnp.sqrt(jnp.maximum(par_eval, 0.0)) * d_perm)])
        rhs_s, s_mat = qr_multiply(aug, qtb_padded, mode="right")
        wa = _tri_solve(s_mat, rhs_s, jnp.diag(s_mat) != 0)
        x_new = jnp.zeros_like(wa).at[ipvt].set(wa)
        wa2_new = diag * x_new
        dx_new = _enorm(wa2_new)
        fp_new = dx_new - delta

        stop = (
            (~jnp.isfinite(fp_new))
            | (jnp.abs(fp_new) <= 0.1 * delta)
            | ((state.parl == 0) & (fp_new <= state.fp) & (state.fp < 0))
            | (it_new >= 10)
        )

        nz_dx_new = (dx_new > 0) & jnp.isfinite(dx_new)
        wa1_c0 = jnp.where(nz_dx_new, d_perm * (wa2_new[ipvt] / jnp.where(nz_dx_new, dx_new, 1.0)), 0.0)
        temp_c = _enorm(_tri_solve(s_mat, wa1_c0, jnp.diag(s_mat) != 0, trans=1))
        valid_c = (delta > 0) & (temp_c > 0)
        parc = jnp.where(valid_c, _hebden_quotient(fp_new, safe_delta, jnp.where(temp_c > 0, temp_c, 1.0)), 0.0)

        parl_new = jnp.where(fp_new > 0, jnp.maximum(state.parl, par_eval), state.parl)
        paru_new = jnp.where(fp_new < 0, jnp.minimum(state.paru, par_eval), state.paru)
        par_cand = jnp.where(jnp.isnan(parc), par_eval, jnp.minimum(jnp.maximum(parl_new, par_eval + parc), fmax))
        return _HebdenState(
            x=x_new,
            par=jnp.where(stop, par_eval, par_cand),
            fp=fp_new,
            parl=parl_new,
            paru=paru_new,
            it=it_new,
            done=state.done | stop,
        )

    final_state = lax.while_loop(
        lambda s: ~s.done,
        hebden_body,
        _HebdenState(x=x_gn, par=par_init, fp=fp0, parl=parl0, paru=paru0, it=jnp.int32(0), done=gn_accept),
    )
    return final_state.x, final_state.par


def levenberg_marquardt(
    residual: Callable[[jax.Array], jax.Array],
    x0: ArrayLike,
    *,
    ftol: float | jax.Array = 1e-8,
    xtol: float | jax.Array = 1e-8,
    gtol: float | jax.Array = 1e-8,
    max_nfev: int | jax.Array | None = None,
    factor: float | jax.Array = 100.0,
) -> LevenbergMarquardtResult:
    """Minimize ``0.5 * sum(residual(x)**2)`` using MINPACK ``lmder`` in pure JAX."""
    x0_arr = jnp.asarray(x0)
    if x0_arr.ndim != 1:
        raise ValueError(f"x0 must be 1-D, got shape {x0_arr.shape}")

    x0_init = x0_arr.astype(jnp.result_type(x0_arr, 0.0))
    f0_raw = jnp.asarray(residual(x0_init))
    if f0_raw.ndim != 1:
        raise ValueError(f"residual(x0) must be 1-D, got shape {f0_raw.shape}")

    dtype = jnp.result_type(x0_init, f0_raw)
    x0_f = x0_arr.astype(dtype)
    f0 = f0_raw.astype(dtype)
    n, m = x0_f.shape[0], f0.shape[0]
    if n == 0 or m < n:
        return LevenbergMarquardtResult(
            x=x0_f, fun=f0, cost=0.5 * jnp.sum(f0 * f0),
            status=jnp.int32(-1), success=jnp.bool_(False), nfev=jnp.int32(0), njev=jnp.int32(0),
        )

    epsmch = jnp.finfo(dtype).eps
    ftol_f = jnp.maximum(jnp.asarray(ftol, dtype=dtype), epsmch)
    xtol_f = jnp.maximum(jnp.asarray(xtol, dtype=dtype), epsmch)
    gtol_f = jnp.maximum(jnp.asarray(gtol, dtype=dtype), epsmch)
    factor_f = jnp.asarray(factor, dtype=dtype)
    max_nfev_i = jnp.asarray(100 * n if max_nfev is None else max_nfev, dtype=jnp.int32)

    fnorm0 = _enorm(f0)
    init_ok = jnp.all(jnp.isfinite(x0_f)) & jnp.all(jnp.isfinite(f0)) & jnp.isfinite(fnorm0) & (max_nfev_i > 0)
    jacobian = jax.jacfwd(lambda z: jnp.asarray(residual(z), dtype=dtype))

    init_state = _State(
        x=x0_f, fvec=f0, fnorm=fnorm0, diag=jnp.ones((n,), dtype=dtype),
        xnorm=jnp.zeros((), dtype=dtype), delta=jnp.zeros((), dtype=dtype), par=jnp.zeros((), dtype=dtype),
        iter_num=jnp.int32(1), nfev=jnp.int32(1), njev=jnp.int32(0),
        status=jnp.where(init_ok, jnp.int32(0), jnp.int32(-1)), done=~init_ok,
    )

    def outer_body(state: _State) -> _State:
        fjac = jacobian(state.x)
        j_ok = jnp.all(jnp.isfinite(fjac))
        fjac_safe = jnp.where(j_ok, fjac, 0.0)
        acnorm = _enorm(fjac_safe)
        qtf, r_mat, ipvt = qr_multiply(fjac_safe, jnp.where(j_ok, state.fvec, 0.0), mode="right", pivoting=True)
        ac_perm = acnorm[ipvt]

        is_first = state.iter_num == 1
        init_diag = jnp.where(acnorm > 0, acnorm, 1.0)
        init_xnorm = _enorm(init_diag * state.x)
        raw_delta = factor_f * init_xnorm
        diag = jnp.maximum(jnp.where(is_first, init_diag, state.diag), acnorm)
        xnorm = jnp.where(is_first, init_xnorm, state.xnorm)
        delta = jnp.where(is_first, jnp.where(raw_delta == 0, factor_f, raw_delta), state.delta)

        nz_fn = j_ok & (state.fnorm > 0)
        r_sums = r_mat.T @ jnp.where(nz_fn, qtf / jnp.where(nz_fn, state.fnorm, 1.0), 0.0)
        nz_ac = nz_fn & (ac_perm > 0)
        gnorm = jnp.max(jnp.where(nz_ac, jnp.abs(r_sums / jnp.where(nz_ac, ac_perm, 1.0)), 0.0))

        gtol_hit = j_ok & (gnorm <= gtol_f)
        status_g = jnp.where(~j_ok, jnp.int32(-1), jnp.where(gtol_hit, jnp.int32(1), state.status))
        iter0 = state.iter_num

        def inner_body(s: _State) -> _State:
            lm_x, lm_par = _lmpar(r_mat, ipvt, s.diag, qtf, s.delta, s.par)
            p = -lm_x
            x_trial = s.x + p
            pnorm = _enorm(s.diag * p)
            delta_adj = jnp.where(s.iter_num == 1, jnp.minimum(s.delta, pnorm), s.delta)

            f_trial = jnp.asarray(residual(x_trial), dtype=dtype)
            nfev_new = s.nfev + jnp.int32(1)
            fnorm1 = _enorm(f_trial)
            trial_finite = jnp.all(jnp.isfinite(f_trial)) & jnp.isfinite(fnorm1)

            nz_fnorm = s.fnorm > 0
            safe_fnorm = jnp.where(nz_fnorm, s.fnorm, 1.0)
            can_reduce = trial_finite & nz_fnorm & (0.1 * fnorm1 < s.fnorm)
            fn_ratio = jnp.where(can_reduce, fnorm1 / safe_fnorm, 0.0)
            actred = jnp.where(can_reduce, 1.0 - fn_ratio * fn_ratio, -1.0)

            temp1 = jnp.where(nz_fnorm, _enorm(r_mat @ p[ipvt]) / safe_fnorm, 0.0)
            temp2 = jnp.where(nz_fnorm, (jnp.sqrt(jnp.maximum(lm_par, 0.0)) * pnorm) / safe_fnorm, 0.0)
            t1_sq, t2_sq = temp1 * temp1, temp2 * temp2
            prered, dirder = t1_sq + 2.0 * t2_sq, -(t1_sq + t2_sq)

            nz_pre = trial_finite & (prered != 0)
            ratio = jnp.where(nz_pre, actred / jnp.where(nz_pre, prered, 1.0), 0.0)

            denom = dirder + 0.5 * actred
            temp_neg = jnp.where(denom != 0, 0.5 * dirder / jnp.where(denom != 0, denom, 1.0), 0.1)
            temp = jnp.where(actred >= 0, jnp.asarray(0.5, dtype=dtype), temp_neg)
            # MINPACK enorm returns NaN for any NaN or for two or more infs (inf / inf); NaN skips the 0.1 shrink.
            minpack_nan = jnp.any(jnp.isnan(f_trial)) | (jnp.sum(jnp.isinf(f_trial)) >= 2)
            big_increase = (~minpack_nan) & (0.1 * jnp.where(minpack_nan, 0.0, fnorm1) >= s.fnorm)
            temp = jnp.where(big_increase | (temp < 0.1), jnp.asarray(0.1, dtype=dtype), temp)

            shrunk = ratio <= 0.25
            do_expand = (lm_par == 0) | (ratio >= 0.75)
            delta_new = jnp.where(shrunk, temp * jnp.minimum(delta_adj, pnorm / 0.1),
                                  jnp.where(do_expand, pnorm / 0.5, delta_adj))
            par_new = jnp.where(shrunk, lm_par / temp, jnp.where(do_expand, 0.5 * lm_par, lm_par))

            accepted = trial_finite & (ratio >= 1e-4)
            x_new = jnp.where(accepted, x_trial, s.x)
            xnorm_new = jnp.where(accepted, _enorm(s.diag * x_trial), s.xnorm)

            f_ok = trial_finite & (jnp.abs(actred) <= ftol_f) & (prered <= ftol_f) & (0.5 * ratio <= 1.0)
            x_ok = delta_new <= xtol_f * xnorm_new
            status_step = jnp.select([f_ok & x_ok, x_ok, f_ok],
                                     [jnp.int32(4), jnp.int32(3), jnp.int32(2)], jnp.int32(0))
            return s._replace(
                x=x_new,
                fvec=jnp.where(accepted, f_trial, s.fvec),
                fnorm=jnp.where(accepted, fnorm1, s.fnorm),
                xnorm=xnorm_new,
                delta=delta_new,
                par=par_new,
                iter_num=jnp.where(accepted, s.iter_num + jnp.int32(1), s.iter_num),
                nfev=nfev_new,
                status=status_step,
                done=(status_step != 0) | (nfev_new >= max_nfev_i),
            )

        return lax.while_loop(
            lambda s: (~s.done) & (s.iter_num == iter0),
            inner_body,
            state._replace(
                diag=jnp.where(gtol_hit | (~j_ok), state.diag, diag),
                xnorm=xnorm,
                delta=delta,
                njev=state.njev + jnp.int32(1),
                status=status_g,
                done=(~j_ok) | gtol_hit,
            ),
        )

    final = lax.while_loop(lambda s: ~s.done, outer_body, init_state)
    cost = 0.5 * jnp.sum(final.fvec * final.fvec)
    success = (final.status > 0) & jnp.all(jnp.isfinite(final.x)) & jnp.isfinite(cost)
    return LevenbergMarquardtResult(
        x=final.x,
        fun=final.fvec,
        cost=cost,
        status=final.status,
        success=success,
        nfev=final.nfev,
        njev=final.njev,
    )
