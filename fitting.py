"""Least-squares QU fitting for the Faraday-depolarization models in
:mod:`polvista.models`.

Distilled from the `qu_fit()` pipeline in `QU_fitting and model comparison.ipynb`:
just its single `scipy.optimize.least_squares` call (soft-L1 loss, whitened by
each point's q/u sigma) from one initial guess -- the notebook's multi-start
retries and MCMC refinement are not reproduced here.

Each model's EVPA (X-kind) parameters are period-pi angles, but
`scipy.optimize.least_squares` only knows how to do plain bounded-linear
search -- fit directly on X and it's boxed to e.g. (-pi/2, pi/2], with a hard
seam at the boundary that coincides with exactly where posterior/likelihood
mass tends to sit (near +-90 deg). A bounded optimizer can get stuck hard
against that edge instead of continuing "around" it. `qu_fit.py`'s MultiNest
pipeline sidesteps the analogous problem for its nested-sampling prior by
declaring every X dimension periodic to the sampler itself (MultiNest's
`wrapped_params`, dynesty's `periodic`), so the unit cube has no seam there
at all (see `x_from_cube()`). `least_squares` has no such option, so the fix
here is different in mechanism but the same idea: for each
free (p, X) pair -- amplitude and EVPA always appear together in every model
here -- the optimizer is handed the unconstrained Cartesian pair
(a, b) = (p*cos(2X), p*sin(2X)) instead, i.e. it fits the complex amplitude
p*e^(2iX) directly (see `to_cartesian`/`from_cartesian`). Going all the way
around the EVPA circle is then just walking around the origin in (a, b)
space -- there's no seam for the optimizer to get stuck against, and
p = hypot(a, b) >= 0 comes out automatically. The model function itself is
never touched: (a, b) is converted back to physical (p, X) before every
`model(wl, params)` call.
"""
import numpy as np
from scipy.optimize import least_squares

from polvista.models import MODELS, C, intensity_shape, is_composite, pinned_nu_min, stokes_I

EPS = 1e-10


# ── Bandwidth depolarization ──────────────────────────────────────────────────
# Gauss-Legendre nodes per channel: at least BW_NODES, more when the largest
# Faraday depth allowed (`phi_max`) makes the phase exp(2i phi lambda^2) turn
# by span = 2|phi|delta(lambda^2) radians across a channel. n >= span/2 + 16
# integrates it to <1e-9 (the minimum needed is ~span/2.8 for large spans).
BW_NODES = 32


def bw_nodes_needed(phi_max, dl2_max):
    """Gauss-Legendre nodes per channel for |phi| <= `phi_max` [rad/m^2]
    across channels up to `dl2_max` [m^2] wide in lambda^2."""
    return max(BW_NODES, int(np.ceil(phi_max * dl2_max)) + 16)


def channel_dl2(nu_hz, width_hz):
    """Width of each channel in lambda^2 [m^2]: (c/nu_lo)^2 - (c/nu_hi)^2."""
    nu_hz, width_hz = np.asarray(nu_hz, dtype=float), np.abs(np.asarray(width_hz, dtype=float))
    return (C / (nu_hz - width_hz / 2)) ** 2 - (C / (nu_hz + width_hz / 2)) ** 2


def bw_depol_phi50(nu_hz, width_hz):
    """Faraday depth [rad/m^2] at which the most bandwidth-depolarized
    channel (largest width in lambda^2: the lowest-frequency one when the
    widths are equal) has lost half its polarized signal: sqrt(3)/delta
    lambda^2 (Brentjens & de Bruyn 2005, eq. 15; RM-Tools' default
    phi_max). Beyond it the data rapidly lose sensitivity to the source."""
    return float(np.sqrt(3) / np.max(channel_dl2(nu_hz, width_hz)))


class ChannelAverage:
    """Forward model of bandwidth depolarization: what a correlator channel
    (or a whole spectral window averaged to one channel) of width
    `chan_width_hz` around each centre `C/wl` actually records.

    Q and I are each averaged over the channel and the data point is their
    ratio, so the model point is <P I>/<I> with P = q + iu the model's own
    fractional polarization and I(nu) its Stokes I shape (models.stokes_I:
    the spectral index alpha, or the two-component weights), integrated
    with Gauss-Legendre nodes uniform in frequency (a flat bandpass): enough
    of them for |phi| up to `phi_max` (see bw_nodes_needed; default: as many
    as BW_NODES allow). The spectral pivot stays at the data's own lowest
    centre frequency (models.pinned_nu_min), as for a point-sampled fit.

    Passed as `chan` to weighted_residuals and everything that calls it;
    chan=None evaluates the model at the channel centres instead."""

    def __init__(self, wl, chan_width_hz, phi_max=None):
        nu = C / np.asarray(wl, dtype=float)
        width = np.abs(np.broadcast_to(np.asarray(chan_width_hz, dtype=float), nu.shape))
        dl2_max = float(channel_dl2(nu, width).max())
        n_nodes = BW_NODES if phi_max is None else bw_nodes_needed(phi_max, dl2_max)
        x, w = np.polynomial.legendre.leggauss(n_nodes)
        nodes = nu[:, None] + 0.5 * width[:, None] * x[None, :]
        self.chan_width_hz = width.copy()
        self.wl_nodes = (C / nodes).ravel()
        self.weights = w / 2.0
        self.shape = nodes.shape
        self.nu_min = float(nu.min()) / 1e6  # MHz, models' nu_min convention
        # Largest |phi| [rad/m^2] these nodes integrate accurately.
        self.phi_max = (n_nodes - 16) / dl2_max if dl2_max > 0 else np.inf

    def __len__(self):
        return self.shape[0]

    def __call__(self, model, pars):
        spec = MODELS[model]
        with pinned_nu_min(self.nu_min):
            P = np.asarray(model(self.wl_nodes, pars))
        if spec.n_components > 1 or spec.indices('alpha'):
            I = stokes_I(self.wl_nodes, spec.n_components, pars, nu_min=self.nu_min)
        else:
            I = np.ones_like(self.wl_nodes)
        I = I.reshape(self.shape)
        return ((P.reshape(self.shape) * I) @ self.weights) / (I @ self.weights)


def channel_average(wl, chan_width_hz, phi_max=None):
    """ChannelAverage for data at `wl` [m] with channel widths
    `chan_width_hz` (scalar or per point), or None when there are none."""
    if chan_width_hz is None:
        return None
    return ChannelAverage(wl, chan_width_hz, phi_max)


def weighted_residuals(params, wl, y_obs, sigma, model, chan=None):
    """Real/imag residuals of `model(wl, params)` against complex q+i*u data
    `y_obs`, whitened by the corresponding real/imag entries of `sigma`.
    With `chan` (a ChannelAverage for these same data points) the model is
    averaged over each channel instead -- see ChannelAverage."""
    y_model = model(wl, params) if chan is None else chan(model, params)
    dy = y_model - y_obs
    res_real = dy.real / (sigma.real + EPS)
    res_imag = dy.imag / (sigma.imag + EPS)
    return np.concatenate([res_real, res_imag])


def pX_free_pairs(spec, fixed):
    """(p_idx, X_idx) index pairs from `spec` -- every model pairs each
    amplitude ('p'-kind) with the EVPA ('X'-kind) it multiplies -- that are
    eligible for the unconstrained-Cartesian reparametrization (see module
    docstring), i.e. neither half is held fixed. A pair with only one half
    fixed falls back to fitting the other half directly in physical,
    bounded-linear form: the Cartesian trick only makes sense when both
    halves of a pair are actually free to move together."""
    return [(pi, xi) for pi, xi in zip(spec.indices('p'), spec.indices('X'))
            if pi not in fixed and xi not in fixed]


def to_cartesian(params, pX_pairs):
    """Physical (p, X) -> unconstrained Cartesian (a, b) for each pair in
    `pX_pairs`: a = p*cos(2X), b = p*sin(2X). Every other slot passes
    through unchanged. Returns a new list."""
    params = list(params)
    for pi, xi in pX_pairs:
        p, X = params[pi], params[xi]
        params[pi], params[xi] = p * np.cos(2 * X), p * np.sin(2 * X)
    return params


def from_cartesian(params, pX_pairs):
    """Inverse of `to_cartesian`: (a, b) -> (p, X) = (hypot(a, b),
    0.5*atan2(b, a)), which lands X already wrapped to (-pi/2, pi/2].
    Mutates and returns `params`."""
    for pi, xi in pX_pairs:
        a, b = params[pi], params[xi]
        params[pi], params[xi] = float(np.hypot(a, b)), 0.5 * float(np.arctan2(b, a))
    return params


def qu_fit(wl, q, q_err, u, u_err, model, param_init, bounds, fixed=None, chan=None):
    """Fit `model`'s parameters to fractional Stokes q=Q/I, u=U/I data via
    weighted nonlinear least squares.

    `fixed` is an optional {param_index: value} map of parameter slots to
    hold constant (e.g. the spectral epsilon/alpha params, which QU-only
    data can't constrain) -- only the remaining slots are actually passed
    to the optimizer.

    Every free (amplitude, EVPA) pair is fit in an unconstrained Cartesian
    reparametrization rather than directly on the physical, bounded-linear
    parameters -- see the module docstring for why. Each Cartesian
    component is boxed to [-p_max, p_max] (p_max = that pair's own upper
    amplitude bound) -- a looser cap than the physical disk |p|<=p_max
    (its corners reach p=p_max*sqrt(2)), but least_squares only needs a
    sane box, not a tight one, and this fully removes the EVPA boundary
    problem instead of just relocating it.

    `chan` (optional ChannelAverage): model bandwidth depolarization, see
    weighted_residuals.

    Returns (best_pars, result): `best_pars` is the full parameter list
    (fixed slots included, at their fixed value; reparametrized pairs
    converted back to physical (p, X)) in the same order as `param_init`;
    `result` is the underlying scipy `OptimizeResult` (its `.x` is in the
    optimizer's own, partly-Cartesian units -- only used elsewhere for its
    length/convergence/nfev, never its values).
    """
    fixed = fixed or {}
    spec = MODELS[model]
    pX_pairs = pX_free_pairs(spec, fixed)

    free_idx = [i for i in range(len(param_init)) if i not in fixed]

    def full_params(free_vals):
        pars = list(param_init)
        for i, v in zip(free_idx, free_vals):
            pars[i] = v
        for i, v in fixed.items():
            pars[i] = v
        return pars

    def residuals(free_vals, wl, y_obs, sigma, model):
        pars = from_cartesian(full_params(free_vals), pX_pairs)
        return weighted_residuals(pars, wl, y_obs, sigma, model, chan)

    param_init_cart = to_cartesian(param_init, pX_pairs)
    p0 = [param_init_cart[i] for i in free_idx]
    lo = [bounds[0][i] for i in free_idx]
    hi = [bounds[1][i] for i in free_idx]
    for pi, xi in pX_pairs:
        p_max = bounds[1][pi]
        for i in (pi, xi):
            j = free_idx.index(i)
            lo[j], hi[j] = -p_max, p_max

    y_obs = np.asarray(q) + 1j * np.asarray(u)
    sigma = np.asarray(q_err) + 1j * np.asarray(u_err)

    result = least_squares(
        residuals, p0, args=(wl, y_obs, sigma, model),
        bounds=(lo, hi), loss='soft_l1', jac='2-point', x_scale='jac',
        ftol=1e-15, xtol=1e-15, gtol=1e-15, max_nfev=10000,
    )

    return from_cartesian(full_params(result.x), pX_pairs), result


def curve_statistics(pars, n_free, wl, q, q_err, u, u_err, model, chan=None):
    """chi-squared (raw, reduced), ln L, AIC/AICc/BIC of `model(wl, pars)`
    against q/u data, counting `n_free` free parameters -- see
    fit_statistics, which wraps this for a qu_fit() result. Also used by the
    Comparison tab's Stats button for curves that weren't fitted at all."""
    y_obs = np.asarray(q) + 1j * np.asarray(u)
    sigma = np.asarray(q_err) + 1j * np.asarray(u_err)
    wres = weighted_residuals(pars, wl, y_obs, sigma, model, chan)
    chi2 = float(np.sum(wres**2))

    n = 2 * len(wl)          # real+imag residuals count as separate data points
    k = n_free
    dof = n - k

    loglike = -0.5 * chi2 - log_norm_const(sigma)

    aic = 2 * k - 2 * loglike
    aicc = aic + (2 * k * (k + 1)) / (dof - 1) if dof > 1 else float('nan')
    bic = k * np.log(n) - 2 * loglike

    return {
        'chi2': chi2, 'dof': dof,
        'chi2_red': chi2 / dof if dof > 0 else float('nan'),
        'loglike': loglike, 'aic': aic, 'aicc': aicc, 'bic': bic,
        'n_free': k, 'n_data': n, 'bw_depol': chan is not None,
    }


def fit_statistics(best_pars, result, wl, q, q_err, u, u_err, model, chan=None):
    """Goodness-of-fit summary for a qu_fit() result: chi-squared (raw,
    reduced), the Gaussian log-likelihood of the whitened q/u residuals,
    AIC/AICc/BIC, and the optimizer's own convergence report.

    ll uses the standard independent-Gaussian normalization ln(2*pi*sigma_q*
    sigma_u) for the same residuals qu_fit() minimizes (weighted_residuals)
    -- the same normalization (log_norm_const, defined below) the Bayesian
    (MultiNest) path's own bayesian_loglike() uses, so ln L/AIC/BIC values
    are directly comparable between the two fitting schemes for the same
    data and model. Unlike the Bayesian path's loglike(), this does not add
    phi/dphi alias soft priors -- those regularize MultiNest's sampling,
    not this least-squares objective.
    """
    stats = curve_statistics(best_pars, len(result.x), wl, q, q_err, u, u_err, model, chan)
    # n_free: free (non-fixed) parameters actually optimized
    stats.update(converged=bool(result.success), nfev=int(result.nfev))
    return stats


def estimate_alpha(freq, I):
    """Least-squares power-law index of I(nu) ~ (nu/nu_min)**alpha, anchored
    through I(nu_min)=1 exactly (no free intercept) to match the models' own
    normalization convention -- so this only estimates the *shape*, not a
    separate amplitude. `freq` and `I` need not be sorted. Returns 0.0 if
    every point is at the same frequency (slope undefined).

    QU-only fitting can't constrain alpha (it has no effect on Q/I, U/I --
    see stokes_I()'s docstring), so this is a direct closed-form regression
    against the loaded I(nu) data instead, used only to make the displayed
    Stokes I/Q/U curve track the real intensity spectrum; see
    MainWindow.run_fit."""
    freq = np.asarray(freq)
    I = np.asarray(I)
    i0 = np.argmin(freq)
    x = np.log(freq / freq[i0])
    y = np.log(I / I[i0])
    denom = np.sum(x * x)
    if denom == 0:
        return 0.0
    return float(np.sum(x * y) / denom)


def estimate_spectral_shape(freq, I, shape, alpha_init, nu0_init=None, T_init=None, beta_init=None,
                             nu0_bounds=None, T_bounds=None, beta_bounds=None,
                             fit_nu0=False, fit_T=False, fit_beta=False):
    """Nonlinear regression of loaded I(nu) data against the single-
    component normalized intensity shape I'(nu; nu0, alpha, shape, T, beta)
    (models.intensity_shape -- the caller must only invoke this for a
    single-component model whose own Spectrum-box shape is 'ssa',
    'thermal', or 'logparabola'; plain 'powerlaw' has a closed form, see
    estimate_alpha), anchored the same way estimate_alpha is: log(I/I[i0])
    fit against log(I'/I'[i0]) at the lowest-frequency point i0, no free
    intercept.

    Unlike a plain power law, alpha/T/beta appear inside a turnover or
    curvature term under 'ssa'/'thermal'/'logparabola' (see
    intensity_shape), so there's no closed form -- this is a genuine
    nonlinear least-squares solve (scipy `least_squares`, same machinery
    `qu_fit` itself uses).

    `alpha` always joins the regression, except under 'thermal' (there
    it's inert -- see intensity_shape). `nu0`/`T`/`beta` join only when
    the matching `fit_nu0`/`fit_T`/`fit_beta` flag is set (that
    parameter's own slider "fixed" checkbox unchecked, see
    MainWindow.fit_spectrum_lsq), each boxed to its own `nu0_bounds`/
    `T_bounds`/`beta_bounds`, and seeded from its own `nu0_init`/`T_init`/
    `beta_init` -- freq/nu0_bounds must share freq's own frequency unit
    (only ratios matter, so any consistent unit works; MainWindow uses Hz
    throughout).

    Returns (alpha_est, nu0_est, T_est, beta_est) -- any parameter not fit
    (including alpha itself under 'thermal') is just its own *_init echoed
    back. Falls back to every *_init value if every point is at the same
    frequency (shape undefined), if there's nothing at all to fit, or if
    the solve doesn't converge."""
    freq = np.asarray(freq)
    I = np.asarray(I)
    i0 = np.argmin(freq)
    if np.all(freq == freq[i0]):
        return alpha_init, nu0_init, T_init, beta_init
    target = np.log(I / I[i0])

    fit_alpha = shape != 'thermal'
    free_names, x0, lo, hi = [], [], [], []
    if fit_alpha:
        free_names.append('alpha'); x0.append(alpha_init); lo.append(-np.inf); hi.append(np.inf)
    if fit_nu0:
        lo_nu0, hi_nu0 = nu0_bounds
        free_names.append('nu0'); x0.append(nu0_init); lo.append(lo_nu0); hi.append(hi_nu0)
    if fit_T:
        lo_T, hi_T = T_bounds
        free_names.append('T'); x0.append(T_init); lo.append(lo_T); hi.append(hi_T)
    if fit_beta:
        lo_beta, hi_beta = beta_bounds
        free_names.append('beta'); x0.append(beta_init); lo.append(lo_beta); hi.append(hi_beta)

    if not free_names:
        return alpha_init, nu0_init, T_init, beta_init

    def residual(p):
        values = dict(zip(free_names, p))
        Iprime = intensity_shape(
            freq, values.get('nu0', nu0_init), values.get('alpha', alpha_init), shape,
            T=values.get('T', T_init), beta=values.get('beta', beta_init))
        return np.log(Iprime / Iprime[i0]) - target

    result = least_squares(residual, x0=x0, bounds=(lo, hi))
    if not result.success:
        return alpha_init, nu0_init, T_init, beta_init
    values = dict(zip(free_names, result.x))
    return (float(values['alpha']) if fit_alpha else alpha_init,
            float(values['nu0']) if fit_nu0 else nu0_init,
            float(values['T']) if fit_T else T_init,
            float(values['beta']) if fit_beta else beta_init)


def estimate_shape_2comp(freq, I, eps, nu0_1_init, nu0_2_init, alpha_init,
                          nu0_bounds, fit_nu0_1, fit_nu0_2, shape1, shape2,
                          T1_init=None, T2_init=None, beta1_init=None, beta2_init=None,
                          fit_T1=False, fit_T2=False, fit_beta1=False, fit_beta2=False,
                          T_bounds=None, beta_bounds=None):
    """Two-component counterpart of estimate_spectral_shape: nonlinear
    regression of loaded I(nu) data against a shared-alpha blend
    eps*I'(nu; nu0_1, alpha, shape1, T1, beta1) +
    (1-eps)*I'(nu; nu0_2, alpha, shape2, T2, beta2) (see intensity_shape)
    -- each component in its own shape, which need not match the other's
    (a 'powerlaw' component and an 'ssa' component can be blended
    together) -- anchored the same log(I/I[i0]) way. alpha is always
    shared between both components -- QU-only fitting has only one real
    I(nu) dataset to anchor it to, same reasoning FIT_FIXED_EPSILON
    already relies on (see MainWindow.fit_spectrum_lsq) -- except it drops
    out of the regression entirely when both components are 'thermal'
    (there it's inert for both, see intensity_shape, and would just be an
    unconstrained dead dimension).

    nu0_1/nu0_2, T1/T2, and beta1/beta2 are each independently fit or held
    pinned at their own *_init, per fit_nu0_1/fit_nu0_2/fit_T1/fit_T2/
    fit_beta1/fit_beta2 (each parameter's own slider's own fixed checkbox,
    see MainWindow.fit_spectrum_lsq/build_nu0_slider/build_temp_slider/
    build_beta_slider -- always False for a component whose own shape
    doesn't use that parameter, e.g. fit_T1 for a 'powerlaw' component 1),
    rather than forced equal to the other component's own value: whichever
    subset of these end up free (alongside alpha, unless both components
    are 'thermal') go into one joint nonlinear solve together.

    Returns (alpha_est, nu0_1_est, nu0_2_est, T1_est, T2_est, beta1_est,
    beta2_est) -- anything not fit is just its own *_init echoed back
    (including alpha itself when both components are 'thermal'). Falls
    back to every *_init value if every point is at the same frequency
    (shape undefined) or the solve doesn't converge."""
    freq = np.asarray(freq)
    I = np.asarray(I)
    i0 = np.argmin(freq)
    fallback = (alpha_init, nu0_1_init, nu0_2_init, T1_init, T2_init, beta1_init, beta2_init)
    if np.all(freq == freq[i0]):
        return fallback
    target = np.log(I / I[i0])

    fit_alpha = not (shape1 == 'thermal' and shape2 == 'thermal')

    # Build the free-parameter vector dynamically: whichever of these is
    # free gets its own slot, boxed to its own bounds.
    free_names, x0, lo, hi = [], [], [], []
    if fit_nu0_1:
        lo_nu0, hi_nu0 = nu0_bounds
        free_names.append('nu0_1'); x0.append(nu0_1_init); lo.append(lo_nu0); hi.append(hi_nu0)
    if fit_nu0_2:
        lo_nu0, hi_nu0 = nu0_bounds
        free_names.append('nu0_2'); x0.append(nu0_2_init); lo.append(lo_nu0); hi.append(hi_nu0)
    if fit_T1:
        lo_T, hi_T = T_bounds
        free_names.append('T1'); x0.append(T1_init); lo.append(lo_T); hi.append(hi_T)
    if fit_T2:
        lo_T, hi_T = T_bounds
        free_names.append('T2'); x0.append(T2_init); lo.append(lo_T); hi.append(hi_T)
    if fit_beta1:
        lo_beta, hi_beta = beta_bounds
        free_names.append('beta1'); x0.append(beta1_init); lo.append(lo_beta); hi.append(hi_beta)
    if fit_beta2:
        lo_beta, hi_beta = beta_bounds
        free_names.append('beta2'); x0.append(beta2_init); lo.append(lo_beta); hi.append(hi_beta)
    if fit_alpha:
        free_names.append('alpha'); x0.append(alpha_init); lo.append(-np.inf); hi.append(np.inf)

    if not free_names:
        return fallback

    def residual(p):
        values = dict(zip(free_names, p))
        alpha = values.get('alpha', alpha_init)
        Iprime = (eps * intensity_shape(freq, values.get('nu0_1', nu0_1_init), alpha, shape1,
                                         T=values.get('T1', T1_init), beta=values.get('beta1', beta1_init))
                  + (1.0 - eps) * intensity_shape(freq, values.get('nu0_2', nu0_2_init), alpha, shape2,
                                                   T=values.get('T2', T2_init), beta=values.get('beta2', beta2_init)))
        return np.log(Iprime / Iprime[i0]) - target

    result = least_squares(residual, x0=x0, bounds=(lo, hi))
    if not result.success:
        return fallback
    values = dict(zip(free_names, result.x))
    return (float(values['alpha']) if fit_alpha else alpha_init,
            float(values['nu0_1']) if fit_nu0_1 else nu0_1_init,
            float(values['nu0_2']) if fit_nu0_2 else nu0_2_init,
            float(values['T1']) if fit_T1 else T1_init,
            float(values['T2']) if fit_T2 else T2_init,
            float(values['beta1']) if fit_beta1 else beta1_init,
            float(values['beta2']) if fit_beta2 else beta2_init)


# ── Bayesian (MultiNest) fitting ─────────────────────────────────────────────
# Ported, down-scoped from ~/Downloads/pipe/qu_fit.py's MultiNest pipeline:
# the unit-cube prior (X periodic to the sampler, phi/dphi optionally
# log-uniform), the pymultinest.run() call itself, and
# post-sampling mode-family clustering (union-find over raw MultiNest modes,
# picking the family whose own marginal-median point best explains the
# data). Deliberately dropped relative to that pipeline: the phi/dphi
# "alias" soft-priors (barely move the likelihood here) and any
# per-parameter fixed/free bookkeeping -- MultiNest below always samples
# every non-spectral-kind parameter of the model; only the model's
# `alpha`/`eps`-kind spectral params are excluded (see `pol_idx`), fed in
# already-fit from a least-squares pre-fit (see
# MainWindow.run_sampling_fit in app.py). Single-process only: no
# MPI/joblib/ProcessPoolExecutor anywhere -- polvista fits one model at a
# time.
import json
import math
import os
import sys
import contextlib
import threading
import time

from scipy.special import logsumexp

# Label switching: when two components of a composite model are exchangeable
# -- swapping their parameter blocks leaves the model function unchanged --
# the raw posterior contains every genuine solution once under each
# labeling. Which pairs those are is not fixed in advance: it depends on the
# components' screen types and, for a weighted model, on the spectral
# parameters (epsilon/alpha) the run held fixed, so it's checked numerically
# once the run is done -- see exchange_pairs.
EXCHANGE_TOL = 1e-6
EXCHANGE_N_TEST = 6
MAX_GROUP_SIZE = 720


def _exchange_test_point(spec, rng):
    """A random full-length parameter vector at physically moderate values
    (so |P| stays well away from 0 or underflow at typical wavelengths, where
    a lopsided test could pass vacuously)."""
    pars = []
    for par, lo, hi in zip(spec.params, spec.bounds[0], spec.bounds[1]):
        k = par.kind
        if k == 'p':
            pars.append(rng.uniform(0.1, 0.6))
        elif k == 'X':
            pars.append(rng.uniform(-1.4, 1.4))
        elif k == 'phi':
            pars.append(rng.choice([-1, 1]) * 10 ** rng.uniform(2, 4.5))
        elif k == 'dphi':
            pars.append(10 ** rng.uniform(1, 3.5))
        else:
            pars.append(rng.uniform(max(lo, 0.1 * hi), hi) if hi > lo else lo)
    return pars


def exchange_pairs(model, spectral_pars, wl, idx_pol=None, force=False):
    """Component pairs (i, j), 0-indexed, of a composite `model` that are
    exchangeable for a run holding `spectral_pars` ({full index: value})
    fixed: pairs whose parameter blocks have identical kinds and whose swap
    leaves model(wl, pars) unchanged (to EXCHANGE_TOL, at EXCHANGE_N_TEST
    random test points) -- so same-type components of a classic model, but of
    a weighted model only where the fixed epsilon/alphas also make the two
    equivalent. Pairs with a component not fully in `idx_pol` (a parameter
    held fixed by a sampled_idx override) are skipped. `force` skips the
    numeric test and accepts every pair of components with matching parameter
    kinds (a caller's explicit degenerate_pair=True). [] for non-composites."""
    if not is_composite(model):
        return []
    spec = MODELS[model]
    blocks = [(o, sz) for _, o, sz in model.composite['terms']]
    kinds = [p.kind for p in spec.params]
    sampled = set(range(len(spec.params))) if idx_pol is None else set(idx_pol)
    rng = np.random.default_rng(7)
    tests = [_exchange_test_point(spec, rng) for _ in range(EXCHANGE_N_TEST)]
    for t in tests:
        for i, v in spectral_pars.items():
            t[i] = v
    wl = np.asarray(wl, dtype=float)
    base = [model(wl, t) for t in tests]

    pairs = []
    for i in range(len(blocks)):
        for j in range(i + 1, len(blocks)):
            (oi, si), (oj, sj) = blocks[i], blocks[j]
            if si != sj or kinds[oi:oi + si] != kinds[oj:oj + sj]:
                continue
            if not all(k in sampled for k in list(range(oi, oi + si)) + list(range(oj, oj + sj))):
                continue
            ok = True
            for t, ref in ([] if force else zip(tests, base)):
                sw = list(t)
                sw[oi:oi + si], sw[oj:oj + sj] = t[oj:oj + sj], t[oi:oi + si]
                scale = np.max(np.abs(ref)) + 1e-12
                if np.max(np.abs(model(wl, sw) - ref)) > EXCHANGE_TOL * scale:
                    ok = False
                    break
            if ok:
                pairs.append((i, j))
    return pairs


def exchange_classes(model, spectral_pars, wl, idx_pol=None):
    """Groups of mutually exchangeable components (lists of 0-indexed
    component numbers, size >= 2) -- the connected components of
    exchange_pairs()."""
    pairs = exchange_pairs(model, spectral_pars, wl, idx_pol)
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in pairs:
        parent[find(i)] = find(j)
    classes = {}
    for x in list(parent):
        classes.setdefault(find(x), []).append(x)
    return [sorted(c) for c in classes.values() if len(c) > 1]


def exchange_perms(model, spectral_pars, wl, idx_pol, force=False):
    """Every non-identity label permutation under which the posterior is
    symmetric, as index arrays local to `idx_pol` (the sampled params, in
    order): the group generated by the swaps of exchange_pairs(). One array
    for a single exchangeable pair, 5 for three mutually exchangeable
    components (S3), and so on; [] when there is no symmetry."""
    pairs = exchange_pairs(model, spectral_pars, wl, idx_pol, force)
    if not pairs:
        return []
    pos = {full: loc for loc, full in enumerate(idx_pol)}
    blocks = [(o, sz) for _, o, sz in model.composite['terms']]
    ndim = len(idx_pol)
    gens = []
    for i, j in pairs:
        g = np.arange(ndim)
        for t in range(blocks[i][1]):
            a, b = pos[blocks[i][0] + t], pos[blocks[j][0] + t]
            g[a], g[b] = b, a
        gens.append(g)
    identity = tuple(range(ndim))
    group = {identity}
    frontier = [identity]
    while frontier and len(group) <= MAX_GROUP_SIZE:
        nxt = []
        for h in frontier:
            for g in gens:
                c = tuple(np.asarray(h)[g])
                if c not in group:
                    group.add(c)
                    nxt.append(c)
        frontier = nxt
    group.discard(identity)
    return [np.array(g) for g in sorted(group)]


def ordered_phi_groups(model, spectral_pars, wl, idx_pol, order_cube):
    """Cube positions of each exchangeable component's Faraday depth, one list
    (in component order) per exchange_classes() class. The samplers only
    accept phi_i > phi_{i+1} within each (phi_in_order), so one labeling of
    every solution is sampled. [] when no components are exchangeable."""
    kinds = [p.kind for p in MODELS[model].params]
    cube_pos = {idx_pol[local]: c for c, local in enumerate(order_cube)}
    groups = []
    for cls in exchange_classes(model, spectral_pars, wl, idx_pol):
        blocks = [model.composite['terms'][k][1:] for k in cls]
        # first phi-kind parameter: the field-gradient screen has a D_phi too
        phis = [next((i for i in range(o, o + sz) if kinds[i] == 'phi'), None) for o, sz in blocks]
        if None not in phis:
            groups.append([cube_pos[i] for i in phis])
    return groups


def phi_in_order(x, groups):
    """Whether the parameters `x` (physical values, cube order; a row or an
    (N, ndim) array) obey the ordering of ordered_phi_groups()."""
    ok = True
    for g in groups:
        for a, b in zip(g, g[1:]):
            ok = ok & (x[..., a] > x[..., b] if isinstance(x, np.ndarray) else x[a] > x[b])
    return ok


def phi_order_lnz(groups):
    """ln of the factor the ordering cuts the prior volume by (m! per class of
    m components): what to add to an evidence computed with rejected points
    counted as zero likelihood over the full prior."""
    return sum(math.lgamma(len(g) + 1) for g in groups)


# Non-winning families below this evidence_share (%) are dropped from
# `other_families` entirely (folded into `dropped` instead) -- see
# best_family().
MIN_FAMILY_EVIDENCE_SHARE = 1.0


def pol_idx(spec):
    """Indices of `spec`'s params that MultiNest actually samples -- every
    kind except the spectral 'alpha'/'eps' ones (QU-only data can't
    constrain those; they're supplied already-fit, see multinest_fit)."""
    return [i for i, p in enumerate(spec.params) if p.kind not in ('alpha', 'eps')]


def log_norm_const(sigma_complex):
    """Sum[log(2*pi * sigma_qi * sigma_ui)] normalization for the
    independent-Gaussian QU likelihood: each (q_j, u_j) pair is two
    independent real Gaussians, so their joint normalization is
    (2*pi*sigma_qj*sigma_uj)^-1, the standard bivariate-uncorrelated-
    Gaussian constant -- constant in the fit parameters, but needed for
    ln L (and the family-lnZ score it feeds) to be an absolute, comparable
    quantity rather than just something to minimize. Shared by both fitting
    paths (fit_statistics()'s least-squares ln L and bayesian_loglike()'s
    MultiNest ln L both call this), so their reported ln L/AIC/BIC are on
    the same absolute scale and can be compared directly."""
    sigma_real = sigma_complex.real + EPS
    sigma_imag = sigma_complex.imag + EPS
    return np.sum(np.log(2 * np.pi * sigma_real * sigma_imag))


def bayesian_loglike(model, pars, wl, y, y_errs, chan=None):
    """Plain Gaussian QU log-likelihood of `model(wl, pars)` against
    complex data `y` (=q+i*u) with complex errors `y_errs` -- the same
    likelihood multinest_fit()'s own loglike() optimizes, so this is what
    best_family() uses to score each candidate mode-family's winner."""
    wres = weighted_residuals(pars, wl, y, y_errs, model, chan)
    return -0.5 * float(np.sum(wres ** 2)) - float(log_norm_const(y_errs))


# ── Circular (period-pi) EVPA statistics ───────────────────────────────────────
# X (EVPA) is physically periodic with period pi (a polarization line has no
# arrowhead), but a plain bounded-linear prior draws it on (-pi/2, pi/2]. When
# posterior mass sits near +-90 deg, that coincides with the sampler's own hard
# box edge, and MultiNest's ellipsoidal clustering sees the two sides of the
# wrap as maximally far apart -- producing a mode truncated/inflated hard
# against the boundary. Declaring X periodic to the sampler (x_from_cube(),
# below) fixes the draw itself; these three provide circular-safe
# distance/median/percentile statistics for consuming the resulting samples.
def wrap_pm_halfpi(x):
    """Wrap an angle (radians) into (-pi/2, pi/2], respecting pi-periodicity."""
    return ((x + np.pi / 2) % np.pi) - np.pi / 2


def circular_delta(xi, xj):
    """Shortest signed difference xi-xj for a period-pi angular quantity,
    magnitude <= pi/2. Use for X-kind parameters in distance metrics."""
    return wrap_pm_halfpi(xi - xj)


def circular_median_pctl(X_samples, prob=0.68):
    """Marginal median + asymmetric (lo, hi) prob-mass errors for a
    period-pi circular quantity (EVPA), robust to wraparound at +-pi/2.

    Method: work in theta=2*X space (period 2*pi, ordinary circular stats
    apply), find the circular mean direction, shift all samples so that
    direction sits at 0, take ordinary median/percentile on the shifted
    values, then map the *position* back through the shift+halving, and
    take half-widths directly from the shifted (still-linear, un-wrapped)
    interval."""
    theta = 2.0 * np.asarray(X_samples)
    mean_theta = np.arctan2(np.mean(np.sin(theta)), np.mean(np.cos(theta)))
    shifted = ((theta - mean_theta + np.pi) % (2 * np.pi)) - np.pi

    med_s = np.median(shifted)
    lo_q, hi_q = (1 - prob) / 2 * 100, (1 + prob) / 2 * 100
    lo_s, hi_s = np.percentile(shifted, [lo_q, hi_q])

    X_median = wrap_pm_halfpi((mean_theta + med_s) / 2.0)
    err_lo = (med_s - lo_s) / 2.0
    err_hi = (hi_s - med_s) / 2.0
    return X_median, err_lo, err_hi


def median_pctl_errs(samples, prob=0.68):
    """Point estimate + asymmetric error bars for a posterior sample array
    -- marginal median per column plus the equal-tailed `prob`-mass
    interval around it. Non-circular; X-kind columns are overridden with
    circular_median_pctl() by callers."""
    pars = np.median(samples, axis=0)
    ndim = samples.shape[1]
    lo_q, hi_q = (1 - prob) / 2 * 100, (1 + prob) / 2 * 100
    errs = np.zeros((2, ndim))
    for i in range(ndim):
        lo, hi = np.percentile(samples[:, i], [lo_q, hi_q])
        errs[0, i] = pars[i] - lo
        errs[1, i] = hi - pars[i]
    return pars, errs


# ── Mode-family clustering (post-sampling, MultiNest-only) ────────────────────
# All of the functions below operate in "pol_idx-local" index space -- i.e.
# `kinds` here is `kinds_pol` (the kind of each MultiNest-sampled parameter,
# in pol_idx order), not the model's full parameter list.
def mode_id_indices(kinds):
    """Indices (local to `kinds`) of the 'identifying' params (X, phi,
    dphi) -- the ones used to decide whether two raw MultiNest modes are
    the same family. Excludes amplitude (p) and shape (scale) params,
    which can differ between otherwise-identical solutions without
    changing the physical identity of the mode."""
    idx = [i for i, k in enumerate(kinds) if k in ('X', 'phi')]
    idx += [i for i, k in enumerate(kinds) if k == 'dphi']
    return sorted(idx)


def mode_summary(pars_raw, weight, logz, kinds, rng):
    """Resample a raw MultiNest mode's samples (already in pol_idx-local
    order) by its own weight column, and compute a circular-safe
    mean/sigma per parameter."""
    idx = rng.choice(len(weight), size=5000, replace=True, p=weight / weight.sum())
    resampled = pars_raw[idx]
    mean, errs = median_pctl_errs(resampled)
    for j, k in enumerate(kinds):
        if k == 'X':
            med, elo, ehi = circular_median_pctl(resampled[:, j])
            mean[j] = med
            errs[0, j] = elo
            errs[1, j] = ehi
    sigma = (errs[0] + errs[1]) / 2.0
    return dict(weight=weight, pars_raw=pars_raw, logz=logz, mean=mean, sigma=sigma)


def id_param_distance(mode_i, mean_j, sigma_j, id_idx, kinds):
    """Normalized chi-like distance from `mode_i` to a (mean, sigma) pair
    over `id_idx` -- circular delta for X-kind, linear for phi/dphi-kind."""
    diffs, sig = [], []
    for k in id_idx:
        d = (circular_delta(mode_i['mean'][k], mean_j[k]) if kinds[k] == 'X'
             else (mode_i['mean'][k] - mean_j[k]))
        diffs.append(d)
        sig.append(np.sqrt(mode_i['sigma'][k] ** 2 + sigma_j[k] ** 2))
    diffs = np.array(diffs)
    sig = np.where(np.array(sig) < 1e-12, 1e-12, sig)
    return float(np.sqrt(np.sum((diffs / sig) ** 2)))


def id_param_distance_rows(samples, ref, ref_sigma, id_idx, kinds):
    """Vectorized id_param_distance(): per-row normalized chi-like distance
    from every row of `samples` (N, ndim, pol_idx-local order) to a single
    (ref, ref_sigma) point, over `id_idx` -- circular delta for X-kind,
    linear otherwise. Building block for relabel_swap_symmetric()'s
    per-sample direct-vs-swapped assignment."""
    total = np.zeros(len(samples))
    for k in id_idx:
        d = (circular_delta(samples[:, k], ref[k]) if kinds[k] == 'X'
             else (samples[:, k] - ref[k]))
        sig = ref_sigma[k] if ref_sigma[k] > 1e-12 else 1e-12
        total += (d / sig) ** 2
    return np.sqrt(total)


def circular_mean_pm_halfpi(x):
    """Circular mean of period-pi angles (radians), wrapped into
    (-pi/2, pi/2] -- see wrap_pm_halfpi/circular_delta. Unlike a linear
    mean, well-defined even for a sample split across the wrap seam."""
    theta = 2.0 * np.asarray(x)
    mean_theta = np.arctan2(np.mean(np.sin(theta)), np.mean(np.cos(theta)))
    return wrap_pm_halfpi(mean_theta / 2.0)


def relabel_swap_symmetric(pooled, id_idx, kinds, perms, rng, n_iter=10, n_restarts=20):
    """Relabel `pooled` (N, ndim, pol_idx-local order) onto one consistent
    labeling for an exchange-symmetric family, applying to each row
    whichever of the symmetry group's `perms` (see exchange_perms; the
    identity is implicit) brings it closest to the family's own centroid.
    Returns the relabeled (N, ndim) array.

    Needed because MultiNest's own mode-finding isn't symmetry-aware: it
    can lump several label-permuted branches of an exactly degenerate
    posterior into one raw mode, so `pooled` may itself be an even mix of
    labelings rather than one consistent one.

    Uses constrained Lloyd's-algorithm clustering (one symmetry-related
    cluster per group element): each pass reassigns every row to whichever
    labeling is closest to a running centroid (by normalized per-parameter
    distance over the "identifying" params, mode_id_indices()), then refits
    the centroid from its own newly-aligned rows, denoising the same way a
    whole-mode weighted mean does but from a self-consistently-labeled
    subset. Since this only converges to *a* fixed point, not necessarily the
    best one, `n_restarts` independent random starting pivots are tried and
    the labeling with the lowest total per-sample distance is kept; only
    which labeling ends up called "identity" is arbitrary (downstream stats
    only need one consistent labeling, see best_family())."""
    n = len(pooled)
    ndim = pooled.shape[1]
    all_perms = [np.arange(ndim)] + [np.asarray(p) for p in perms]
    permuted = np.stack([pooled[:, p] for p in all_perms])  # (G, N, ndim)
    rows = np.arange(n)

    # Fixed per-parameter scale from the *unpermuted* pool as a whole
    # (combines between/within-cluster spread either way -- circular/linear
    # std, unlike mean, doesn't cancel out under an even label mix, so it's
    # a safe normalization even before any relabeling has happened, and
    # -- being restart-independent -- makes restarts' costs comparable).
    sigma = np.ones(ndim)
    for k in id_idx:
        col = pooled[:, k]
        if kinds[k] == 'X':
            m = circular_mean_pm_halfpi(col)
            sigma[k] = max(float(np.std(wrap_pm_halfpi(col - m))), 1e-6)
        else:
            sigma[k] = max(float(np.std(col)), 1e-6)

    def assign(ref):
        dist = np.stack([id_param_distance_rows(permuted[g], ref, sigma, id_idx, kinds)
                         for g in range(len(all_perms))], axis=1)
        label = dist.argmin(axis=1)
        return label, float(dist[rows, label].sum())

    best_label, best_cost = None, np.inf
    for _ in range(n_restarts):
        label, cost = assign(pooled[rng.integers(n)])
        for _ in range(n_iter):
            aligned = permuted[label, rows]
            ref = np.zeros(ndim)
            for k in id_idx:
                col = aligned[:, k]
                ref[k] = circular_mean_pm_halfpi(col) if kinds[k] == 'X' else np.mean(col)
            new_label, cost = assign(ref)
            if np.array_equal(new_label, label):
                break
            label = new_label
        if cost < best_cost:
            best_cost, best_label = cost, label

    return permuted[best_label, rows]


def union_find_merge(modes, threshold, id_idx, kinds, perms=None):
    """Group raw mode indices [0, len(modes)) into families. Every raw
    mode is its own family by default (no proximity-based merging -- a
    broad/multi-peaked pooled posterior would poorly represent its family
    even with a fine total evidence_share). The only merge is for
    exchange-symmetric models (`perms` given, see exchange_perms): two raw
    modes are the same physical solution under a label permutation, merged
    since they're one solution labeled differently, not two distinct ones.
    For a single swap (len(perms)==1) this is a strict mutual-nearest-
    neighbor pairing by permuted distance (each mode merges only with the one
    mode that is *also* its own nearest match, and only below `threshold`),
    not transitive union-find over a distance graph -- a real exact-symmetry
    solution has exactly one twin, so this caps every merged group at 2 raw
    modes and makes chaining (A-B-C lumped together despite A/C being
    unrelated) structurally impossible. A larger group (|perms|+1 labelings)
    merges greedily by increasing distance, capping each merged group at that
    size, for the same reason."""
    n = len(modes)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx

    if perms and n > 1:
        dist = np.full((n, n), np.inf)
        for i in range(n):
            for j in range(n):
                if i != j:
                    dist[i, j] = min(id_param_distance(
                        modes[i], modes[j]['mean'][pm], modes[j]['sigma'][pm], id_idx, kinds) for pm in perms)
        if len(perms) == 1:
            nearest = dist.argmin(axis=1)
            for i in range(n):
                j = int(nearest[i])
                if nearest[j] == i and dist[i, j] < threshold:
                    union(i, j)
        else:
            size = {i: 1 for i in range(n)}
            cap = len(perms) + 1
            order = sorted((dist[i, j], i, j) for i in range(n) for j in range(i + 1, n)
                           if min(dist[i, j], dist[j, i]) < threshold)
            for _, i, j in order:
                ri, rj = find(i), find(j)
                if ri != rj and size[ri] + size[rj] <= cap:
                    union(ri, rj)
                    size[find(ri)] = size[ri] + size[rj]

    groups = {}
    for i in range(n):
        r = find(i)
        groups.setdefault(r, []).append(i)
    return list(groups.values())


def family_chi2(model, pars, wl, y, y_errs, ndim, chan=None):
    """Reduced chi2 of `model(wl, pars)` (`pars` full-length) against
    complex data `y` (= q + i u) with complex errors `y_errs`. `ndim` is
    the number of actually-sampled (non-spectral) parameters, not
    `len(pars)` -- the spectral alpha/eps slots in `pars` were fixed by
    the least-squares pre-fit, not fit here, so they don't count against
    degrees of freedom. q and u residuals are whitened by their own
    errors (weighted_residuals), as in the likelihood: dividing |dy| by
    |sigma_q + i sigma_u| would put 2 sigma^2 under each pair and halve chi2."""
    dof = 2 * len(wl) - ndim
    return float(np.sum(weighted_residuals(pars, wl, y, y_errs, model, chan) ** 2) / dof)


def cube_order(kinds_pol):
    """Cube-order permutation over `kinds_pol` (pol_idx-local order):
    X-kind positions first, then phi-kind, then everything else.
    `cube_order[i]` is the pol_idx-local position placed at cube position
    i. X-kind params are periodic cube dimensions (x_from_cube,
    periodic_dims), so they come first and their indices are simply
    0..n_X-1; `n_clustering_params` (the leading X+phi
    dimensions) drives MultiNest's own live-point clustering, so EVPA and
    Faraday depth together decide which raw modes are treated as distinct
    during sampling."""
    X_idx    = [i for i, k in enumerate(kinds_pol) if k == 'X']
    phi_idx  = [i for i, k in enumerate(kinds_pol) if k == 'phi']
    rest_idx = [i for i in range(len(kinds_pol)) if i not in X_idx and i not in phi_idx]
    return X_idx + phi_idx + rest_idx


def x_from_cube(u):
    """Map unit-cube coordinate u in [0,1] linearly to X in [-pi/2, pi/2].

    One full turn of the cube coordinate is exactly one EVPA period (pi), and
    both samplers are told the X dimensions are periodic (periodic_dims), so
    u=0 and u=1 -- X=-90 and X=+90 deg, the same physical angle -- are the
    same point to the sampler: there's no seam for a mode to be cut at. This
    requires the X prior to span the full period; a narrower X prior must not
    be marked periodic."""
    return np.pi * u - np.pi / 2


def periodic_dims(kinds_cube):
    """Cube-order indices of the X-kind (EVPA) dimensions: the ones to pass
    to MultiNest as `wrapped_params` and to dynesty as `periodic`."""
    return [i for i, k in enumerate(kinds_cube) if k == 'X']


# Substrings identifying MultiNest console lines to drop, and the header
# line that precedes them with no useful content of its own -- see
# filter_fd_lines().
MULTINEST_SUPPRESSED_SUBSTRINGS = ('converging towards the edge of the prior',)
MULTINEST_SUPPRESSED_HEADERS    = ('MultiNest Warning!',)


@contextlib.contextmanager
def filter_fd_lines(fd_num, block_substrings, hold_substrings=()):
    """Redirect a raw OS file descriptor through a line filter that drops
    any line containing one of `block_substrings`, passing everything else
    through unchanged to the original stream.

    Needed because MultiNest's own diagnostic text (e.g. "MultiNest
    Warning!" followed by "Parameter N of mode M is converging towards the
    edge of the prior") is written directly by the compiled Fortran
    library via the low-level file descriptor, bypassing Python's
    sys.stdout entirely -- so nothing at the Python level can intercept or
    selectively filter it. A plain fd-to-/dev/null redirect would silence
    everything MultiNest prints, not just this one warning, so instead a
    pipe + background thread pumps the fd's output line-by-line, dropping
    only matches (and their surrounding blank-line padding)."""
    saved_fd = os.dup(fd_num)
    passthrough_fd = os.dup(fd_num)
    read_fd, write_fd = os.pipe()

    def _pump():
        pending = []          # buffered blank/header lines, not yet resolved
        after_block = False   # just dropped a blocked line -> swallow trailing blanks

        def is_blank(s):
            return s.strip() == ''

        with os.fdopen(read_fd, 'r', errors='replace') as reader, \
             os.fdopen(passthrough_fd, 'w') as out:
            for line in reader:
                if any(s in line for s in block_substrings):
                    pending = []  # drop whatever was buffered along with this blocked line
                    after_block = True
                    continue
                if after_block and is_blank(line):
                    continue  # swallow blank padding trailing the dropped block
                after_block = False
                if is_blank(line) or any(s in line for s in hold_substrings):
                    pending.append(line)
                    continue
                if pending:
                    out.writelines(pending)
                    pending = []
                out.write(line)
                out.flush()
            if pending:
                out.writelines(pending)
                out.flush()

    pump = threading.Thread(target=_pump, daemon=True)
    pump.start()

    os.dup2(write_fd, fd_num)
    os.close(write_fd)
    try:
        yield
    finally:
        os.dup2(saved_fd, fd_num)  # restore original stream; drops the pipe's write end -> EOF for the pump
        os.close(saved_fd)
        pump.join()


def best_family(model, outputfiles_basename, wl, y, y_errs, spectral_pars,
                  idx_pol, order_cube, threshold=3.0, prob=0.68, degenerate_pair=None, param_scale=None,
                  chan=None):
    """Identify the raw-MultiNest-mode family for `model`'s already-
    completed run at `outputfiles_basename` (matching multinest_fit()'s
    own outputfiles_basename convention), and return (pooled_samples,
    pars, errs, evidence_share, winner_chi2, winner_lnZ, other_families,
    dropped, winner_evidence_lnZ): the winning family's own pooled samples
    / point-estimate (pol_idx-local order) / evidence share / chi2 /
    point-lnZ, plus other surviving families with at least
    `MIN_FAMILY_EVIDENCE_SHARE`% evidence share (top 4) and a summary of
    everything else dropped, and the winner's own volume-integrated
    log-evidence (`evidence_lnZ`, distinct from `winner_lnZ`, the point
    log-likelihood -- logsumexp'ing every family/mode's own evidence_lnZ,
    including dropped ones, reproduces MultiNest's global_evidence). Each
    `other_families` entry has the same shape as the winner ('samples',
    'pars'/'errs', 'evidence_share', 'chi2', 'lnZ', 'evidence_lnZ') so a
    caller can treat any of them as a fully-fledged candidate result (see
    app.SamplingMixin's Corner-tab family switcher).

    Parses `outputfiles_basename + 'post_separate.dat'` and
    analyzer.get_mode_stats() for each raw mode's samples/local evidence,
    undoes the cube reordering (`order_cube`), groups modes into families
    (union_find_merge() -- one family per raw mode, except
    exchange-symmetric components merged under their label permutations;
    see its own docstring), pools each family's members by weight and, for
    a swap-symmetric family, relabels the pool onto one consistent side
    (relabel_swap_symmetric()), then picks the winner among families
    clearing `MIN_FAMILY_EVIDENCE_SHARE`% (or every candidate, if none do)
    by highest point log-likelihood at its own marginal median
    (`bayesian_loglike`) -- not the same as `evidence_share`, since a
    broad/multi-peaked family can have a large evidence_share while its
    marginal median sits in a low-density gap between sub-peaks.

    `param_scale` ({full param index: factor}, optional) rescales those
    sampled columns as they're read -- how a run sampled under a legacy
    parameter convention (see models.legacy_dphi_scale) is reinterpreted
    under the current one; the likelihood is then evaluated on the rescaled
    values, with the (constant) Jacobian leaving evidences unchanged.

    Raises FileNotFoundError if post_separate.dat is missing (e.g. the run
    wasn't sampled with multimodal=True) rather than silently degrading.
    """
    import pymultinest

    spec = MODELS[model]
    kinds_pol = [spec.params[i].kind for i in idx_pol]
    ndim = len(idx_pol)

    sep_path = outputfiles_basename + 'post_separate.dat'
    if not os.path.exists(sep_path):
        raise FileNotFoundError(
            f'{sep_path} not found -- was this model fit with multimodal=True?')

    with open(sep_path) as f:
        content = f.read()
    blocks = [b for b in content.split('\n\n\n') if b.strip()]

    analyzer = pymultinest.Analyzer(n_params=ndim, outputfiles_basename=outputfiles_basename)
    mode_stats = analyzer.get_mode_stats()['modes']
    assert len(mode_stats) == len(blocks), (len(mode_stats), len(blocks))
    local_logz = [m['local log-evidence'] for m in mode_stats]

    rng = np.random.default_rng(42)
    modes = []
    for block, logz in zip(blocks, local_logz):
        rows = np.array([[float(v) for v in line.split()] for line in block.strip().splitlines()])
        weight = rows[:, 0]
        pars_cube_order = rows[:, 2:2 + ndim]
        pars_pol = np.zeros_like(pars_cube_order)
        pars_pol[:, order_cube] = pars_cube_order
        for full, scale in (param_scale or {}).items():
            pars_pol[:, list(idx_pol).index(full)] *= scale
        modes.append(mode_summary(pars_pol, weight, logz, kinds_pol, rng))

    return best_family_from_modes(modes, model, wl, y, y_errs, spectral_pars, idx_pol,
                                  threshold=threshold, prob=prob, degenerate_pair=degenerate_pair, chan=chan)


def best_family_from_modes(modes, model, wl, y, y_errs, spectral_pars, idx_pol,
                           threshold=3.0, prob=0.68, degenerate_pair=None, chan=None):
    """The sampler-independent half of best_family(): group already-built
    raw `modes` (mode_summary() dicts, pol_idx-local column order, each with
    its own local log-evidence under 'logz') into families, pool each
    family's samples, and pick the winner -- see best_family() for the
    return value and the selection rules. MultiNest's modes come from its
    post_separate.dat (best_family); dynesty's are built by clustering its
    weighted samples (dynesty_modes)."""
    spec = MODELS[model]
    ndim_full = len(spec.params)
    kinds_pol = [spec.params[i].kind for i in idx_pol]
    ndim = len(idx_pol)

    def expand(pol_pars):
        full = [0.0] * ndim_full
        for i, v in zip(idx_pol, pol_pars):
            full[i] = v
        for i, v in spectral_pars.items():
            full[i] = v
        return full

    id_idx = mode_id_indices(kinds_pol)
    perms = [] if degenerate_pair is False else exchange_perms(model, spectral_pars, wl, idx_pol,
                                                              force=degenerate_pair is True)
    if perms and degenerate_pair is None:
        # A run sampled with ordered phi (every sample obeys it) has one
        # labeling already, and relabeling would break the ordering. Runs
        # saved before the ordering hold both labelings and are relabeled.
        order_cube = cube_order(kinds_pol)
        groups = ordered_phi_groups(model, spectral_pars, wl, idx_pol, order_cube)
        if groups and all(phi_in_order(m['pars_raw'][m['weight'] > 0][:, order_cube], groups).all()
                          for m in modes):
            perms = []
    groups = union_find_merge(modes, threshold, id_idx, kinds_pol, perms)

    family_logz = [logsumexp([modes[k]['logz'] for k in g]) for g in groups]
    total_logz  = logsumexp(family_logz)
    family_shares = [float(np.exp(lz - total_logz) * 100) for lz in family_logz]

    pool_rng = np.random.default_rng(123)
    candidates = []
    for group, share, lz in zip(groups, family_shares, family_logz):
        member_logz = np.array([modes[k]['logz'] for k in group])
        member_share = np.exp(member_logz - logsumexp(member_logz))
        n_per_member = np.maximum(np.round(member_share * 20000).astype(int), 1)

        parts = []
        for k, n_i in zip(group, n_per_member):
            w = modes[k]['weight']
            idx = pool_rng.choice(len(w), size=n_i, replace=True, p=w / w.sum())
            parts.append(modes[k]['pars_raw'][idx])
        pooled_samples = np.concatenate(parts, axis=0)

        if perms:
            pooled_samples = relabel_swap_symmetric(pooled_samples, id_idx, kinds_pol, perms, pool_rng)

        pars, errs = median_pctl_errs(pooled_samples, prob=prob)
        for j, k in enumerate(kinds_pol):
            if k == 'X':
                med, elo, ehi = circular_median_pctl(pooled_samples[:, j], prob=prob)
                pars[j] = med
                errs[0, j] = elo
                errs[1, j] = ehi

        chi2 = family_chi2(model, expand(pars), wl, y, y_errs, ndim, chan)
        candidates.append(dict(pooled_samples=pooled_samples, pars=pars, errs=errs,
                                evidence_share=share, chi2=chi2, evidence_lnZ=float(lz)))

    eligible = [c for c in candidates if c['evidence_share'] >= MIN_FAMILY_EVIDENCE_SHARE] or candidates
    for c in eligible:
        c['lnZ'] = float(bayesian_loglike(model, expand(c['pars']), wl, y, y_errs, chan))

    best = max(eligible, key=lambda c: c['lnZ'])
    others = sorted((c for c in candidates if c is not best),
                     key=lambda c: -c['evidence_share'])
    significant = [c for c in others if c['evidence_share'] >= MIN_FAMILY_EVIDENCE_SHARE]
    negligible = [c for c in others if c['evidence_share'] < MIN_FAMILY_EVIDENCE_SHARE]
    other_families = [{'samples': c['pooled_samples'], 'pars': c['pars'], 'errs': c['errs'],
                        'evidence_share': c['evidence_share'],
                        'chi2': c['chi2'], 'lnZ': c['lnZ'], 'evidence_lnZ': c['evidence_lnZ']}
                       for c in significant[:4]]
    trimmed = significant[4:] + negligible
    dropped = {'count': len(trimmed),
               'evidence_share': float(sum(c['evidence_share'] for c in trimmed))}
    return (best['pooled_samples'], best['pars'], best['errs'], best['evidence_share'],
            best['chi2'], best['lnZ'], other_families, dropped, best['evidence_lnZ'])


def cube_to_value(kind, u_, kind_bounds):
    """Map one unit-cube coordinate `u_` to its physical parameter value
    for a parameter of the given `kind` -- the prior transform shared by
    multinest_fit() and dynesty_fit(), so both samplers see the identical
    prior. See multinest_fit() for the `kind_bounds` convention."""
    if kind == 'X':
        return x_from_cube(u_)
    if kind == 'phi':
        lo, hi, is_log = kind_bounds['phi']
        if is_log:
            # sign drawn from the cube's own lower/upper half, log10|phi|
            # uniform in [lo, hi] within each half. The negative half runs
            # from -10**hi up to -10**lo, so phi increases monotonically with
            # u_ over the whole cube: -10**lo and +10**lo are neighbours, and
            # a posterior straddling phi = 0 is one connected region to the
            # sampler and to the mode clustering (with the negative half
            # reversed, it was split into two modes at 0).
            if u_ < 0.5:
                sign, u2 = -1.0, 1.0 - u_ / 0.5
            else:
                sign, u2 = 1.0, (u_ - 0.5) / 0.5
            return sign * 10 ** (lo + u2 * (hi - lo))
        return lo + u_ * (hi - lo)
    if kind == 'dphi':
        lo, hi, is_log = kind_bounds['dphi']
        if is_log:
            return 10 ** (lo + u_ * (hi - lo))
        lo = max(lo, 0.0)
        return lo + u_ * (hi - lo)
    lo, hi = kind_bounds[kind]
    return min(max(lo + u_ * (hi - lo), lo), hi)


def value_to_cube(kind, v, kind_bounds):
    """Inverse of cube_to_value(), vectorized over the array `v`: the unit-
    cube coordinate a physical value was drawn from. Needed where a sampler
    returns only physical samples (MultiNest's own output files) but
    split_modes() wants the cube coordinate (phi clustered in log space)."""
    v = np.asarray(v, dtype=float)
    if kind == 'X':
        return (wrap_pm_halfpi(v) + np.pi / 2) / np.pi
    if kind in ('phi', 'dphi'):
        lo, hi, is_log = kind_bounds[kind]
        if is_log:
            u2 = (np.log10(np.maximum(np.abs(v), 1e-300)) - lo) / (hi - lo)
            if kind == 'dphi':
                return u2
            return np.where(v < 0, 0.5 * (1.0 - u2), 0.5 + 0.5 * u2)
        if kind == 'dphi':
            lo = max(lo, 0.0)
        return (v - lo) / (hi - lo)
    lo, hi = kind_bounds[kind]
    return (v - lo) / (hi - lo)


# Sidecar multinest_fit() writes next to an importance-nested-sampling run:
# MultiNest does no mode separation with INS on (no post_separate.dat, one
# "mode"), so the modes are rebuilt from the weighted samples as for dynesty,
# and that needs the prior bounds (value_to_cube) when the run is reloaded.
MULTINEST_INS_FILE = 'ins.json'


def multinest_ins_modes(outputfiles_basename, logz, idx_pol, order_cube, kinds_cube, kinds_pol, kind_bounds,
                        rng, param_scale=None):
    """Raw modes of an importance-nested-sampling MultiNest run: its weighted
    samples (`<basename>.txt`: weight, -2 ln L, params in cube order) split
    into modes by dynesty_modes(), each mode's evidence its weight share of
    the INS global ln Z `logz`."""
    rows = np.loadtxt(outputfiles_basename + '.txt', ndmin=2)
    w = rows[:, 0]
    keep = w > 0
    samples = rows[keep, 2:2 + len(kinds_cube)]
    samples_u = np.column_stack([value_to_cube(k, samples[:, i], kind_bounds) for i, k in enumerate(kinds_cube)])
    logwt = np.log(w[keep] / w[keep].sum()) + logz  # MultiNest's weights sum to 1; dynesty's logwt to ln Z
    return dynesty_modes(samples, samples_u, logwt, logz, idx_pol, order_cube, kinds_cube, kinds_pol,
                         rng, param_scale=param_scale)


def multinest_fit(wl, q, q_err, u, u_err, model, spectral_pars, kind_bounds,
                   outputfiles_basename, n_live_points=400,
                   sampling_efficiency=0.4, evidence_tolerance=0.3,
                   progress_callback=None, n_iter_before_update=100, chan=None,
                   importance_nested_sampling=False):
    """Fit `model` to fractional Stokes q=Q/I, u=U/I data via MultiNest
    nested sampling with multimodal mode-finding enabled, then pick the
    winning mode-family (see best_family()) as the reported point
    estimate.

    `spectral_pars` is a {index: value} map for exactly `model`'s
    `alpha`/`eps`-kind params (from a least-squares pre-fit -- see
    MainWindow.run_sampling_fit in app.py); MultiNest never samples
    them, only every other ('p','X','phi','dphi','scale'-kind) parameter
    -- see `pol_idx`. This split is a fixed property of the model, not a
    dynamic fixed/free choice: every polarization-kind parameter is always
    sampled, regardless of any Visualization-tab slider's own "fixed"
    checkbox.

    `kind_bounds` gives the prior bounds for every sampled kind:
    {'p': (lo,hi), 'scale': (lo,hi), 'phi': (lo,hi,is_log), 'dphi':
    (lo,hi,is_log)} (physical units, e.g. fractional p not percent) -- X
    has no bounds entry, it's always drawn over its full [-pi/2, pi/2]
    range as a periodic dimension (x_from_cube, periodic_dims). phi may be
    sampled negative (a sign is drawn separately in log-uniform mode;
    linear mode's bounds may themselves be signed); dphi may not
    (log-uniform mode never draws a sign; linear mode's lower bound is
    clamped to 0).

    `sampling_efficiency` is MultiNest's own target acceptance efficiency
    (0-1) for its ellipsoidal sampling -- lower values (~0.2-0.3) are
    recommended for a reliable Bayesian evidence
    estimate, higher values (up to ~0.8) trade that off for speed and are
    better suited to parameter estimation alone.

    `progress_callback(n_samples, logZ, logZerr)`, if given, is invoked
    periodically (every `n_iter_before_update` MultiNest iterations) via
    pymultinest's own `dump_callback` -- there's no well-defined "percent
    complete" for nested sampling ahead of time (it runs to an
    evidence-convergence criterion, not a fixed iteration budget), so this
    is the closest thing to progress available to report.

    `chan` (optional ChannelAverage for these data points): model each
    point as the channel average of the model -- bandwidth depolarization,
    see ChannelAverage. None evaluates the model at the channel centres.

    Exchangeable components (exchange_classes) are sampled only with
    phi_1 > phi_2 (> phi_3), and ln Z is for that restricted prior (equal to
    the unordered one, the likelihood being symmetric) -- see
    ordered_phi_groups().

    `importance_nested_sampling`: report MultiNest's INS evidence instead of
    its vanilla nested-sampling one. The vanilla estimate is biased high
    whenever the likelihood has a plateau -- here, the region of large
    sigma_phi where the model is fully depolarized and ln L is bit-identical
    -- because MultiNest removes tied live points one at a time as if each
    shrank the volume by exp(-1/N) (Fowlie, Handley & Su 2020); INS is not
    affected. MultiNest does no mode separation with INS on, so the modes
    are rebuilt from the weighted samples as for dynesty
    (multinest_ins_modes); a MULTINEST_INS_FILE sidecar records the prior
    bounds that needs, for load_previous_run().

    Returns (best_pars, errs, info): `best_pars`/`errs` are full-length
    (spectral slots filled from `spectral_pars`, errs=(0,0) there); `info`
    is a dict of evidence_share/winner_chi2/winner_lnZ/global_evidence/
    global_evidence_err/other_families/dropped for display.
    """
    import pymultinest  # lazy import: keeps fitting.py importable without pymultinest installed

    spec = MODELS[model]
    ndim_full = len(spec.params)
    idx_pol = pol_idx(spec)
    kinds_pol = [spec.params[i].kind for i in idx_pol]
    ndim = len(idx_pol)

    y = np.asarray(q) + 1j * np.asarray(u)
    y_errs = np.asarray(q_err) + 1j * np.asarray(u_err)
    wl = np.asarray(wl)

    order_cube = cube_order(kinds_pol)
    kinds_cube = [kinds_pol[i] for i in order_cube]
    n_clustering_params = sum(1 for k in kinds_cube if k in ('X', 'phi'))
    wrapped = set(periodic_dims(kinds_cube))
    wrapped_params = [1 if i in wrapped else 0 for i in range(ndim)]

    groups = ordered_phi_groups(model, spectral_pars, wl, idx_pol, order_cube)

    def prior(cube, ndim_, nparams):
        for i in range(ndim_):
            cube[i] = cube_to_value(kinds_cube[i], cube[i], kind_bounds)

    def loglike(cube, ndim_, nparams):
        cube_vals = [cube[i] for i in range(ndim_)]
        if not phi_in_order(cube_vals, groups):
            # below MultiNest's logZero: the point is redrawn, and its ln Z is
            # already that of the prior renormalised over the ordered region
            return -1e300
        pol_vals = [None] * ndim
        for i, local_i in enumerate(order_cube):
            pol_vals[local_i] = cube_vals[i]
        m_pars = [0.0] * ndim_full
        for i, v in zip(idx_pol, pol_vals):
            m_pars[i] = v
        for i, v in spectral_pars.items():
            m_pars[i] = v
        wres = weighted_residuals(m_pars, wl, y, y_errs, model, chan)
        return -0.5 * float(np.sum(wres ** 2)) - float(log_norm_const(y_errs))

    def _dump(*args):
        if progress_callback is None:
            return
        try:
            n_samples = int(args[0])
            logZ = float(args[7])
            logZerr = float(args[8])
        except Exception:
            return
        progress_callback(n_samples, logZ, logZerr)

    os.makedirs(os.path.dirname(outputfiles_basename), exist_ok=True)
    with filter_fd_lines(sys.stdout.fileno(), MULTINEST_SUPPRESSED_SUBSTRINGS, MULTINEST_SUPPRESSED_HEADERS):
        pymultinest.run(
            loglike, prior, ndim,
            outputfiles_basename=outputfiles_basename,
            n_live_points=n_live_points, sampling_efficiency=sampling_efficiency,
            multimodal=not importance_nested_sampling,
            importance_nested_sampling=importance_nested_sampling,
            n_clustering_params=n_clustering_params,
            wrapped_params=wrapped_params,
            evidence_tolerance=evidence_tolerance,
            resume=False, verbose=False,
            dump_callback=_dump if progress_callback is not None else None,
            n_iter_before_update=n_iter_before_update,
        )

    analyzer = pymultinest.Analyzer(n_params=ndim, outputfiles_basename=outputfiles_basename)
    # get_mode_stats(), not get_stats(): both carry 'global evidence'/
    # 'global evidence error' (get_stats() is just get_mode_stats() plus a
    # per-dimension marginal-statistics table this function never reads),
    # but get_stats() additionally sorts and numpy.interp's the *entire*
    # posterior column-by-column to build that table -- seconds of wasted
    # work on a run with many samples, all thrown away below.
    stats = analyzer.get_mode_stats()  # 'global evidence' is the INS one on an INS run

    global_logz = stats['global evidence']
    if importance_nested_sampling:
        # INS, unlike the vanilla estimate, integrates over the full prior
        lnz_order = phi_order_lnz(groups)
        global_logz += lnz_order
        with open(outputfiles_basename + MULTINEST_INS_FILE, 'w') as f:
            json.dump({'kind_bounds': kind_bounds, 'lnz_order': lnz_order}, f)
        modes = multinest_ins_modes(outputfiles_basename, global_logz, idx_pol, order_cube, kinds_cube,
                                    kinds_pol, kind_bounds, np.random.default_rng(42))
        best_family_result = best_family_from_modes(modes, model, wl, y, y_errs, spectral_pars, idx_pol, chan=chan)
    else:
        best_family_result = best_family(model, outputfiles_basename, wl, y, y_errs, spectral_pars, idx_pol,
                                         order_cube, chan=chan)
    return assemble_result(spec, idx_pol, spectral_pars, best_family_result,
                             global_logz, stats['global evidence error'], 2 * len(wl), chan)


def expand_pars_errs(ndim_full, pol_idx, pol_pars, pol_errs, spectral_pars):
    """Scatter a pol_idx-local point estimate (`pol_pars`, and `pol_errs`
    in the (2,ndim) lo-row/hi-row convention median_pctl_errs/best_family
    use) back into full-length `best_pars`/`errs` lists -- spectral
    ('alpha'/'eps'-kind) slots filled from `spectral_pars`, errs=(0,0)
    there, matching what every slider/model-curve caller (ParamSlider.set_
    value, ModelPlot/StokesPlot.update_plot) expects. Used by
    assemble_result() for the winning family, and directly by app.py's
    Corner-tab family switcher for whichever other family the user picks
    from its dropdown -- both need the exact same expansion."""
    best_pars = [0.0] * ndim_full
    errs = [(0.0, 0.0)] * ndim_full
    for i, v in zip(pol_idx, pol_pars):
        best_pars[i] = v
    for i, lo, hi in zip(pol_idx, pol_errs[0], pol_errs[1]):
        errs[i] = (lo, hi)
    for i, v in spectral_pars.items():
        best_pars[i] = v
    return best_pars, errs


def assemble_result(spec, pol_idx, spectral_pars, best_family_result,
                      global_evidence, global_evidence_err, n_data, chan=None):
    """Scatter best_family()'s pol_idx-local result back into full-length
    `best_pars`/`errs` (spectral slots filled from `spectral_pars`,
    errs=(0,0) there) and build the `info` dict multinest_fit() and
    load_previous_run() both return -- shared so the two entry points
    (fresh sampling vs. re-clustering an already-completed run) produce
    identical-shaped results that app.py's result handling doesn't need
    to distinguish between.

    `n_data` is `2*len(wl)` (real+imag residuals count as separate data
    points, matching fit_statistics()'s own convention for the
    least-squares path) -- used, with `len(pol_idx)` as the free-parameter
    count, to report chi2/dof/AIC/AICc/BIC in the same format
    fit_statistics() does for a least-squares fit (see
    MainWindow.format_mn_stats), computed from `winner_chi2` (already the
    *reduced* chi2 -- see family_chi2) and `winner_lnZ` (the winning
    family's own point log-likelihood -- see best_family)."""
    pooled_samples, pol_pars, pol_errs, evidence_share, winner_chi2, winner_lnZ, other_families, dropped, \
        winner_evidence_lnZ = best_family_result
    ndim_full = len(spec.params)
    n_free = len(pol_idx)

    best_pars, errs = expand_pars_errs(ndim_full, pol_idx, pol_pars, pol_errs, spectral_pars)

    dof = n_data - n_free
    chi2 = winner_chi2 * dof
    aic = 2 * n_free - 2 * winner_lnZ
    aicc = aic + (2 * n_free * (n_free + 1)) / (dof - 1) if dof > 1 else float('nan')
    bic = n_free * np.log(n_data) - 2 * winner_lnZ

    info = dict(
        evidence_share=evidence_share, winner_chi2=winner_chi2, winner_lnZ=winner_lnZ,
        winner_evidence_lnZ=winner_evidence_lnZ,
        global_evidence=global_evidence, global_evidence_err=global_evidence_err,
        other_families=other_families, dropped=dropped,
        # winner_samples: pol_idx-local order (not full-length) -- the
        # winning family's own pooled posterior, for a caller that wants
        # to draw posterior-sample curves or a corner plot (see
        # MainWindow.apply_posterior_result / build_corner_tab in
        # app.py). pol_idx says which full-model index each column is.
        winner_samples=pooled_samples, pol_idx=list(pol_idx),
        # Same field names/formulas as fit_statistics() (least-squares),
        # fed from the winning family's own chi2/lnL instead -- see
        # MainWindow.format_mn_stats, which reports both in the same
        # layout, and on the same absolute ln L scale (both ultimately go
        # through log_norm_const), so directly comparable to a
        # least-squares fit's AIC/BIC for the same data and model.
        chi2=chi2, dof=dof, chi2_red=winner_chi2, loglike=winner_lnZ,
        aic=aic, aicc=aicc, bic=bic, n_free=n_free, n_data=n_data,
        # Whether the likelihood modelled bandwidth depolarization (`chan`,
        # see ChannelAverage), and the channel widths [Hz] it used.
        bw_depol=chan is not None,
        chan_width_hz=None if chan is None else chan.chan_width_hz,
    )
    return best_pars, errs, info


def load_previous_run(wl, q, q_err, u, u_err, model, spectral_pars, outputfiles_basename,
                        sampled_idx=None, degenerate_pair=None, param_scale=None, chan=None):
    """Re-run best_family()'s mode-family clustering against an already-
    completed MultiNest run at `outputfiles_basename` -- no sampling, just
    re-reads that run's own output files -- for the Sampling tab's "Load
    samples" button (app.py).

    `wl`, `q`/`q_err`, `u`/`u_err`, `spectral_pars` must match what the
    original multinest_fit() call was given (typically round-tripped
    through a sidecar file the caller saved alongside the run's own
    output at fit time -- see MainWindow.run_sampling_fit /
    load_samples_action). Same return contract as multinest_fit():
    (best_pars, errs, info).

    `sampled_idx` (optional): override for which of `model`'s own
    non-alpha/eps ("pol") param indices this particular run actually
    sampled -- defaults to all of them (pol_idx(spec)), but a run
    that also held some p/X/phi/dphi slot fixed (not just alpha/eps) --
    e.g. a qu_fit.py "no dep"/"mid" model variant, which reuses one of
    this app's own full models' formula with one or more dphi slots
    hardcoded to 0 rather than being a separately registered model --
    only ever sampled a subset; every index of `model`'s own params left
    out of `sampled_idx` must then have its own fixed value in
    `spectral_pars` (same mechanism already used for alpha/eps). See
    sampling.SamplingMixin's qu_fit.py-import path (load_samples_action).

    `degenerate_pair` (optional): pass False to skip the exchange-symmetry
    search (see exchange_perms) in the winning-family step, or True to treat
    every kind-compatible component pair as exchangeable -- by default the
    symmetric component pairs are detected numerically (exchange_pairs), and
    a `sampled_idx` override that fixes only one component's dphi (not both,
    not neither) already breaks the symmetry there, so the override is only
    a shortcut for callers that know better (mirrors qu_fit.py's own
    treatment of its asymmetric "mid" variants)."""
    import pymultinest

    spec = MODELS[model]
    idx_pol = sampled_idx if sampled_idx is not None else pol_idx(spec)
    kinds_pol = [spec.params[i].kind for i in idx_pol]
    ndim = len(idx_pol)
    order_cube = cube_order(kinds_pol)

    y = np.asarray(q) + 1j * np.asarray(u)
    y_errs = np.asarray(q_err) + 1j * np.asarray(u_err)
    wl = np.asarray(wl)

    analyzer = pymultinest.Analyzer(n_params=ndim, outputfiles_basename=outputfiles_basename)
    # get_mode_stats(), not get_stats(): both carry 'global evidence'/
    # 'global evidence error' (get_stats() is just get_mode_stats() plus a
    # per-dimension marginal-statistics table this function never reads),
    # but get_stats() additionally sorts and numpy.interp's the *entire*
    # posterior column-by-column to build that table -- seconds of wasted
    # work on a run with many samples, all thrown away below.
    stats = analyzer.get_mode_stats()

    ins_path = outputfiles_basename + MULTINEST_INS_FILE
    global_logz = stats['global evidence']
    if os.path.exists(ins_path):  # INS run: no post_separate.dat, modes rebuilt from the samples
        with open(ins_path) as f:
            saved = json.load(f)
        kind_bounds = {k: tuple(v) for k, v in saved['kind_bounds'].items()}
        global_logz += saved.get('lnz_order', 0.0)  # absent: sampled before phi ordering
        kinds_cube = [kinds_pol[i] for i in order_cube]
        modes = multinest_ins_modes(outputfiles_basename, global_logz, idx_pol, order_cube, kinds_cube,
                                    kinds_pol, kind_bounds, np.random.default_rng(42), param_scale=param_scale)
        best_family_result = best_family_from_modes(modes, model, wl, y, y_errs, spectral_pars, idx_pol,
                                                    degenerate_pair=degenerate_pair, chan=chan)
    else:
        best_family_result = best_family(model, outputfiles_basename, wl, y, y_errs, spectral_pars, idx_pol,
                                         order_cube, degenerate_pair=degenerate_pair, param_scale=param_scale,
                                         chan=chan)
    return assemble_result(spec, idx_pol, spectral_pars, best_family_result,
                             global_logz, stats['global evidence error'], 2 * len(wl), chan)


# ── dynesty backend ───────────────────────────────────────────────────────────
# Dynamic nested sampling (Speagle 2020) as an alternative to MultiNest. Same
# unit-cube prior transform (cube_to_value), same likelihood, same downstream
# mode-family pipeline (best_family_from_modes) -- the one thing dynesty lacks
# is MultiNest's own mode separation (post_separate.dat + per-mode evidences),
# so dynesty_modes() rebuilds raw "modes" from its weighted samples instead.

# Sampling-tab defaults (dynesty's own, except `pfrac` -- 0.7 here rather than
# dynesty's 0.8 -- and `dlogz`, which here is looser than dynesty's 0.01). The
# live-point numbers aren't here: the initial number defaults per model to the
# same ModelSpec.n_live_points preset MultiNest uses, the per-batch number to a
# third of it.
DYNESTY_DEFAULTS = dict(pfrac=0.7, dlogz=0.15)

# File dynesty_fit() writes alongside its own run (basename + this) so Load
# samples can re-cluster the run later without re-sampling -- the counterpart
# of MultiNest's own output files.
DYNESTY_SAMPLES_FILE = 'dynesty_samples.npz'

# split_modes() (used for importance-nested-sampling MultiNest runs, see
# multinest_ins_modes): two clusters of posterior samples are separate raw
# modes if no chain of samples links them with steps smaller than MODE_GAP
# (single-linkage cut, in units of the prior's own extent: the unit-cube
# coordinate for phi, and the circle of circumference 1 for an EVPA).
# Clusters holding less than MODE_MIN_SHARE of the posterior weight are
# absorbed into the nearest larger one rather than reported as modes of their
# own -- sparse posterior tails would otherwise be "shredded" into spurious
# islands (cf. Buchner 2016). dynesty runs use pathdip_modes() instead.
MODE_GAP = 0.05
MODE_MIN_SHARE = 0.005
MODE_N_POINTS = 4000

# pathdip_modes() (dynesty runs): two groups of samples are one mode if some
# path between them never drops more than PATHDIP_DELTA in ln L below the
# lower of their two peaks -- persistence ("ToMATo") clustering of every
# point the sampler recorded, with ln L as the height (Chazal et al. 2013,
# J. ACM 60, 41). See polvista_test/pathdip.txt.
PATHDIP_DELTA = 2.0        # ln L depth that separates two modes
PATHDIP_K = 15             # neighbours per point in the sample graph
PATHDIP_N_SEG = 40         # points tested on each peak-to-peak segment
PATHDIP_MAX_POINTS = 250_000  # above this, cluster a random subset and label the rest by nearest neighbour


def split_modes(samples, samples_u, weights, kinds_cube, rng, gap=MODE_GAP, min_share=MODE_MIN_SHARE,
                n_points=MODE_N_POINTS):
    """Label every posterior sample with a raw-mode index (0..n_modes-1).

    Mirrors what MultiNest clusters on (its `n_clustering_params`): the
    X-kind (EVPA) and phi-kind (Faraday depth) parameters only. `samples` /
    `samples_u` are the physical / unit-cube coordinates in cube order (see
    cube_order), `kinds_cube` the kind of each column. EVPAs are
    period-pi angles, so each enters as the point (cos 2X, sin 2X)/(2 pi) on a
    circle of circumference 1 (no seam to split a mode that straddles +-pi/2);
    phi enters as its own unit-cube coordinate -- so the log-uniform phi
    prior is clustered in log space, as MultiNest does.

    A weighted resample of the samples is single-linkage clustered (scipy),
    cut at `gap`; every sample then takes its nearest resampled point's label.
    """
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial import cKDTree

    cols = []
    for i, k in enumerate(kinds_cube):
        if k == 'X':
            cols += [np.cos(2 * samples[:, i]) / (2 * np.pi), np.sin(2 * samples[:, i]) / (2 * np.pi)]
        elif k == 'phi':
            cols.append(samples_u[:, i])
    n = len(samples)
    if not cols or n < 2:
        return np.zeros(n, dtype=int)
    feats = np.column_stack(cols)

    pick = rng.choice(n, size=min(n_points, n), replace=True, p=weights / weights.sum())
    pts, counts = np.unique(feats[pick], axis=0, return_counts=True)
    if len(pts) < 2:
        return np.zeros(n, dtype=int)
    labels = fcluster(linkage(pts, method='single'), t=gap, criterion='distance') - 1

    share = np.bincount(labels, weights=counts) / counts.sum()
    big = share >= min_share
    if not big.any():  # nothing clears the bar: keep the heaviest cluster only
        big = share == share.max()
    if not big.all():
        keep = big[labels]
        _, nearest = cKDTree(pts[keep]).query(pts[~keep])
        labels = labels.copy()
        labels[~keep] = labels[keep][nearest]
    _, labels = np.unique(labels, return_inverse=True)  # compact 0..n_modes-1

    _, nearest = cKDTree(pts).query(feats)
    return labels[nearest]


def pathdip_modes(samples_u, logl, weights, kinds_cube, cube_loglike, rng, delta=PATHDIP_DELTA, k=PATHDIP_K,
                  min_share=MODE_MIN_SHARE, n_seg=PATHDIP_N_SEG, max_points=PATHDIP_MAX_POINTS):
    """Label every sample with a raw-mode index (0..n_modes-1) by where the
    likelihood itself dips between them, not by distance or sample density.

    `samples_u` are all the sampler's points in unit-cube coordinates (cube
    order, kinds `kinds_cube`), `logl` their ln L, `weights` their posterior
    weights, and `cube_loglike(u)` the same ln L at any cube point (used only
    for the midpoint and segment checks below).

    1. Graph: each point joined to its `k` nearest neighbours. Every
       parameter is in its cube coordinate (so log-uniform phi/sigma_phi in
       log space), an EVPA as the point (cos 2 pi u, sin 2 pi u)/(2 pi) on a
       circle (no seam at +-90 deg), each divided by its posterior spread.
    2. Flooding: points are added in decreasing ln L with a union-find. A
       point with no higher neighbour starts a cluster (a peak). A point
       touching two clusters is on the saddle between them: they merge if
       it lies less than `delta` below the lower peak -- and ln L at the
       midpoint of the joining edge does too, since a graph edge can jump a
       narrow valley no sample landed in.
    3. Clusters holding < `min_share` of the weight are absorbed into the
       neighbour they join across the highest saddle.
    4. Segment check: two remaining clusters also merge if ln L never drops
       more than `delta` below the lower peak along the straight line
       between their peaks (`n_seg` points, X wrapped). The sparse graph
       can show a false dip on a flat plateau (a fully depolarized
       component leaves ln L constant over a prior-sized sheet); a single
       path within `delta` proves the two are one mode.
    """
    from scipy.spatial import cKDTree

    U_all = np.asarray(samples_u, dtype=float)
    n_all, ndim = U_all.shape
    if n_all < 2 or ndim == 0:
        return np.zeros(n_all, dtype=int)
    periodic = np.array([kk == 'X' for kk in kinds_cube])
    L_all = np.where(np.isfinite(logl), logl, -np.inf)

    def features(U, w):
        w = w / w.sum()
        cols = []
        for i in range(ndim):
            if periodic[i]:
                c = np.column_stack([np.cos(2 * np.pi * U[:, i]), np.sin(2 * np.pi * U[:, i])]) / (2 * np.pi)
            else:
                c = U[:, i:i + 1]
            spread = float(np.sqrt(np.sum(w @ (c - w @ c) ** 2)))
            cols.append(c / max(spread, 1e-12))
        return np.hstack(cols)

    sub = np.sort(rng.choice(n_all, max_points, replace=False)) if n_all > max_points else np.arange(n_all)
    U, L, w = U_all[sub], L_all[sub], np.asarray(weights, dtype=float)[sub]
    if w.sum() <= 0:
        w = np.ones(len(sub))
    X = features(U, w)
    n = len(sub)
    _, nbrs = cKDTree(X).query(X, k=min(k + 1, n))
    order = np.argsort(-L, kind='stable')
    rank = np.empty(n, dtype=int)
    rank[order] = np.arange(n)
    parent = np.arange(n)
    peak = L.copy()  # valid at roots

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def between(ua, ub, t):
        d = ub - ua
        d[periodic] = (d[periodic] + 0.5) % 1.0 - 0.5
        m = ua + t * d
        m[periodic] %= 1.0
        return m

    # 2. flooding
    for i in order:
        older = [j for j in nbrs[i, 1:] if rank[j] < rank[i]]
        if not older:
            continue  # a new peak
        parent[i] = find(max(older, key=lambda j: L[j]))
        for j in older:
            ri, rj = find(i), find(j)
            if ri == rj:
                continue
            lo_peak = min(peak[ri], peak[rj])
            if lo_peak - L[i] >= delta:
                continue
            if lo_peak - cube_loglike(between(U[i], U[j], 0.5)) >= delta:
                continue
            hi_r, lo_r = (ri, rj) if peak[ri] >= peak[rj] else (rj, ri)
            parent[lo_r] = hi_r
    roots = np.array([find(i) for i in range(n)])

    # 3. absorb negligible clusters, smallest first
    while True:
        ids, inv = np.unique(roots, return_inverse=True)
        share = np.bincount(inv, weights=w) / w.sum()
        small = np.flatnonzero(share < min_share)
        if len(small) == 0 or len(ids) == 1:
            break
        s_ = small[np.argmin(share[small])]
        members = np.flatnonzero(inv == s_)
        best_L, target = -np.inf, None
        for i in members:
            for j in nbrs[i, 1:]:
                if inv[j] != s_ and min(L[i], L[j]) > best_L:
                    best_L, target = min(L[i], L[j]), roots[j]
        if target is None:  # isolated in the graph: to the heaviest cluster
            target = ids[np.argmax(np.where(np.arange(len(ids)) == s_, -1.0, share))]
        roots[members] = target
    _, lab = np.unique(roots, return_inverse=True)

    # 4. straight-segment check between the remaining clusters' peaks
    n_cl = int(lab.max() + 1)
    pk = [np.flatnonzero(lab == c)[np.argmax(L[lab == c])] for c in range(n_cl)]
    pk_L = [L[i] for i in pk]
    par = list(range(n_cl))

    def find2(x):
        while par[x] != x:
            x = par[x]
        return x
    for a in range(n_cl):
        for b in range(a + 1, n_cl):
            if find2(a) == find2(b):
                continue
            floor = min(pk_L[a], pk_L[b]) - delta
            if all(cube_loglike(between(U[pk[a]], U[pk[b]], t)) >= floor
                   for t in np.linspace(0, 1, n_seg)[1:-1]):
                par[find2(b)] = find2(a)
    _, lab = np.unique([find2(c) for c in lab], return_inverse=True)

    if n == n_all:
        return lab
    out = np.empty(n_all, dtype=int)
    out[sub] = lab
    rest = np.setdiff1d(np.arange(n_all), sub)
    _, nn = cKDTree(X).query(features(np.vstack([U, U_all[rest]]), np.concatenate([w, np.zeros(len(rest))]))[n:])
    out[rest] = lab[nn]
    return out


def cube_loglike_from_bounds(loglike, kinds_cube, kind_bounds):
    """`loglike` (physical, cube-ordered values -> ln L) as a function of
    the unit-cube point instead, through the prior transform."""
    return lambda u: loglike(np.array([cube_to_value(kk, float(x), kind_bounds) for kk, x in zip(kinds_cube, u)]))


def cube_loglike_from_samples(loglike, samples, samples_u):
    """Same as cube_loglike_from_bounds() for a run saved without its prior
    bounds: each coordinate's prior transform is monotonic in its own cube
    coordinate alone, so it is read off the run's own (cube, physical)
    sample pairs by interpolation."""
    maps = []
    for i in range(samples.shape[1]):
        o = np.argsort(samples_u[:, i])
        maps.append((samples_u[o, i], samples[o, i]))
    return lambda u: loglike(np.array([np.interp(x, xp, fp) for x, (xp, fp) in zip(u, maps)]))


def dynesty_modes(samples, samples_u, logwt, logz, idx_pol, order_cube, kinds_cube, kinds_pol,
                  rng, param_scale=None, logl=None, cube_loglike=None):
    """Raw modes (mode_summary() dicts, pol_idx-local column order) from a
    dynesty run's weighted samples -- the stand-in for MultiNest's
    post_separate.dat blocks that best_family_from_modes() consumes.

    The samples are split into modes by pathdip_modes() when `logl` (each
    sample's ln L) and `cube_loglike` are given, else by split_modes().

    A mode's local log-evidence is the run's ln Z plus the log of its share
    of the (normalised) posterior weight: dynesty's importance weights sum
    to Z, so a cluster holding a fraction f of them holds Z_mode = f * Z.
    """
    weights = np.exp(logwt - logz)
    weights = weights / weights.sum()
    if logl is not None and cube_loglike is not None:
        labels = pathdip_modes(samples_u, logl, weights, kinds_cube, cube_loglike, rng)
    else:
        labels = split_modes(samples, samples_u, weights, kinds_cube, rng)

    pars_pol = np.zeros_like(samples)
    pars_pol[:, order_cube] = samples
    for full, scale in (param_scale or {}).items():
        pars_pol[:, list(idx_pol).index(full)] *= scale

    modes = []
    for lab in np.unique(labels):
        sel = labels == lab
        w = weights[sel]
        if w.sum() <= 0:
            continue
        modes.append(mode_summary(pars_pol[sel], w, float(logz + np.log(w.sum())), kinds_pol, rng))
    return modes


def dynesty_loglike(model, spectral_pars, idx_pol, order_cube, wl, y, y_errs, chan=None):
    """ln L of the sampled parameters (physical values in cube order, see
    cube_order), the others fixed at `spectral_pars`: the likelihood
    dynesty_fit() samples, also what pathdip_modes() re-evaluates when a run
    is reloaded."""
    ndim_full = len(MODELS[model].params)
    norm_const = float(log_norm_const(y_errs))

    def loglike(x):
        m_pars = [0.0] * ndim_full
        for i, local_i in enumerate(order_cube):
            m_pars[idx_pol[local_i]] = x[i]
        for i, v in spectral_pars.items():
            m_pars[i] = v
        wres = weighted_residuals(m_pars, wl, y, y_errs, model, chan)
        ll = -0.5 * float(np.sum(wres ** 2)) - norm_const
        return ll if np.isfinite(ll) else -np.inf
    return loglike


def dynesty_fit(wl, q, q_err, u, u_err, model, spectral_pars, kind_bounds,
                outputfiles_basename, nlive_init=None,
                nlive_batch=None, pfrac=DYNESTY_DEFAULTS['pfrac'],
                dlogz=DYNESTY_DEFAULTS['dlogz'], progress_callback=None, seed=None, slices=None, chan=None):
    """Fit `model` to fractional Stokes q=Q/I, u=U/I data via dynesty's
    Dynamic Nested Sampling, then pick the winning mode-family (see
    best_family_from_modes()) as the reported point estimate. Same inputs
    and return value as multinest_fit() -- `spectral_pars`, `kind_bounds`
    and the sampled/fixed split are documented there -- so the two are
    interchangeable for a caller.

    New points are drawn by random slice sampling (`sample='rslice'`).
    dynesty's own 'auto' choice is uniform sampling below 10 dimensions, which
    on multi-component models wastes nearly all its time on proposals outside
    the unit cube and may not converge in any practical time.

    `slices` is the number of slice steps per new point; None (default):
    25 + ndim. dynesty's own 3 + ndim gives too-correlated points here: the
    posteriors come out right but ln Z scatters by several times its reported
    error between runs, with a tail to low values (polvista_test/consistency).

    Sampling hyper-parameters (everything else is dynesty's own default:
    multi-ellipsoid bounds, a single process):

    `nlive_init`  live points of the baseline (static) run that first maps
                  out the posterior. None (default): the model's own
                  ModelSpec.n_live_points, as for MultiNest.
    `nlive_batch` live points of each later batch, added where the weight
                  function says posterior/evidence information is highest.
                  None (default): a third of `nlive_init`.
    `pfrac`       0-1 weight that function gives posterior accuracy (1 = all
                  samples go to the parameter posteriors, 0 = all to the
                  evidence).
    `dlogz`       the baseline run's stopping tolerance: it stops once the
                  estimated remaining evidence would change ln Z by less than
                  this. The later batches are stopped by dynesty's own
                  default criterion (an effective-sample-size target), which
                  this does not control.

    Unlike MultiNest, dynesty does not separate modes itself: they are
    rebuilt afterwards from every sampled point by where ln L dips between
    them (pathdip_modes, via dynesty_modes), with each cluster's evidence
    taken as its share of the global ln Z.

    `progress_callback(n_samples, logZ, logZerr)`, if given, is called
    roughly every quarter second from dynesty's own progress hook.

    The run's weighted samples are saved to
    `outputfiles_basename + DYNESTY_SAMPLES_FILE` (see
    load_previous_dynesty_run()).
    """
    import dynesty  # lazy import: keeps fitting.py importable without dynesty installed

    spec = MODELS[model]
    idx_pol = pol_idx(spec)
    kinds_pol = [spec.params[i].kind for i in idx_pol]
    ndim = len(idx_pol)
    nlive_init = spec.n_live_points if nlive_init is None else nlive_init
    nlive_batch = nlive_init // 3 if nlive_batch is None else nlive_batch

    y = np.asarray(q) + 1j * np.asarray(u)
    y_errs = np.asarray(q_err) + 1j * np.asarray(u_err)
    wl = np.asarray(wl)

    order_cube = cube_order(kinds_pol)
    kinds_cube = [kinds_pol[i] for i in order_cube]

    def prior_transform(cube):
        return np.array([cube_to_value(kinds_cube[i], cube[i], kind_bounds) for i in range(ndim)])

    full_loglike = dynesty_loglike(model, spectral_pars, idx_pol, order_cube, wl, y, y_errs, chan)
    groups = ordered_phi_groups(model, spectral_pars, wl, idx_pol, order_cube)
    lnz_order = phi_order_lnz(groups)

    def loglike(x):
        return full_loglike(x) if phi_in_order(x, groups) else -np.inf

    last_emit = [0.0]

    def print_func(res, niter, ncall, **_kwargs):
        if progress_callback is None:
            return
        now = time.monotonic()
        if now - last_emit[0] < 0.25:
            return
        last_emit[0] = now
        try:
            # sigma(ln Z) ~ sqrt(H/K) (Speagle 2020, eq. A45: H = information,
            # K = live points); the record carries no error itself. K is the
            # baseline run's, so this is only rough once batches vary it.
            err = float(np.sqrt(max(float(res.h), 0.0) / nlive_init))
            progress_callback(int(ncall), float(res.logz) + lnz_order, err if np.isfinite(err) else 0.0)
        except Exception:
            pass

    sampler = dynesty.DynamicNestedSampler(
        loglike, prior_transform, ndim, nlive=nlive_init, sample='rslice',
        slices=25 + ndim if slices is None else slices,
        periodic=periodic_dims(kinds_cube) or None,
        rstate=np.random.default_rng(seed))
    sampler.run_nested(
        nlive_init=nlive_init, nlive_batch=nlive_batch, dlogz_init=dlogz,
        wt_kwargs={'pfrac': pfrac}, print_progress=True, print_func=print_func)
    res = sampler.results

    # dynesty integrates rejected points as zero likelihood over the full
    # prior; logwt shifts with ln Z so that exp(logwt - logz) is unchanged.
    global_logz = float(res.logz[-1]) + lnz_order
    logwt = res.logwt + lnz_order
    global_logz_err = float(res.logzerr[-1])
    os.makedirs(os.path.dirname(outputfiles_basename), exist_ok=True)
    np.savez(outputfiles_basename + DYNESTY_SAMPLES_FILE,
             samples=res.samples, samples_u=res.samples_u, logwt=logwt, logl=res.logl,
             logz=global_logz, logzerr=global_logz_err, kind_bounds=json.dumps(kind_bounds))

    modes = dynesty_modes(res.samples, res.samples_u, logwt, global_logz, idx_pol, order_cube,
                          kinds_cube, kinds_pol, np.random.default_rng(42), logl=res.logl,
                          cube_loglike=cube_loglike_from_bounds(loglike, kinds_cube, kind_bounds))
    best_family_result = best_family_from_modes(modes, model, wl, y, y_errs, spectral_pars, idx_pol, chan=chan)
    return assemble_result(spec, idx_pol, spectral_pars, best_family_result,
                           global_logz, global_logz_err, 2 * len(wl), chan)


def load_previous_dynesty_run(wl, q, q_err, u, u_err, model, spectral_pars, outputfiles_basename,
                              sampled_idx=None, degenerate_pair=None, param_scale=None, chan=None):
    """dynesty's counterpart of load_previous_run(): re-cluster an already-
    completed dynesty_fit() run from the weighted samples it saved at
    `outputfiles_basename + DYNESTY_SAMPLES_FILE`, with no sampling. Same
    arguments and (best_pars, errs, info) return value as load_previous_run()
    -- see there for `sampled_idx`/`degenerate_pair`/`param_scale`."""
    spec = MODELS[model]
    idx_pol = sampled_idx if sampled_idx is not None else pol_idx(spec)
    kinds_pol = [spec.params[i].kind for i in idx_pol]
    order_cube = cube_order(kinds_pol)
    kinds_cube = [kinds_pol[i] for i in order_cube]

    y = np.asarray(q) + 1j * np.asarray(u)
    y_errs = np.asarray(q_err) + 1j * np.asarray(u_err)
    wl = np.asarray(wl)

    path = outputfiles_basename + DYNESTY_SAMPLES_FILE
    if not os.path.exists(path):
        raise FileNotFoundError(f'{path} not found -- was this run sampled with dynesty?')
    saved = np.load(path)
    global_logz, global_logz_err = float(saved['logz']), float(saved['logzerr'])

    # ln L for pathdip_modes' midpoint/segment checks, with the same data and
    # fixed values the run was sampled with. Runs saved before the prior
    # bounds were stored map cube -> physical by interpolating their samples.
    loglike = dynesty_loglike(model, spectral_pars, idx_pol, order_cube, wl, y, y_errs, chan)
    if 'kind_bounds' in saved.files:
        cube_loglike = cube_loglike_from_bounds(loglike, kinds_cube, json.loads(str(saved['kind_bounds'])))
    else:
        cube_loglike = cube_loglike_from_samples(loglike, saved['samples'], saved['samples_u'])
    modes = dynesty_modes(saved['samples'], saved['samples_u'], saved['logwt'], global_logz, idx_pol,
                          order_cube, kinds_cube, kinds_pol, np.random.default_rng(42), param_scale=param_scale,
                          logl=saved['logl'] if 'logl' in saved.files else None, cube_loglike=cube_loglike)
    best_family_result = best_family_from_modes(modes, model, wl, y, y_errs, spectral_pars, idx_pol,
                                                degenerate_pair=degenerate_pair, chan=chan)
    return assemble_result(spec, idx_pol, spectral_pars, best_family_result,
                           global_logz, global_logz_err, 2 * len(wl), chan)


# ── Nested-sampling backend selection ───────────────────────────────────────────
BACKEND_LABELS = {'dynesty': 'dynesty', 'multinest': 'MultiNest'}


def available_backends():
    """{'dynesty': bool, 'multinest': bool}: whether each nested-sampling
    package can be found. A cheap import-free probe (importlib.find_spec) so
    it can run at startup -- pymultinest in particular is slow to import (see
    sampling.warm_up_sampling_imports). It can't tell a pymultinest whose
    compiled libmultinest.so is missing (that only shows up as the SystemExit
    pymultinest raises on import, reported when a fit is started)."""
    from importlib.util import find_spec
    return {'dynesty': find_spec('dynesty') is not None,
            'multinest': find_spec('pymultinest') is not None}


def default_backend(available=None):
    """The backend polvista starts with: dynesty if it's installed (even when
    MultiNest is too), else MultiNest -- also what's used when neither is, so
    the Sampling tab still builds and Fit! reports the missing package."""
    available = available_backends() if available is None else available
    return 'dynesty' if available['dynesty'] else 'multinest'
