"""Parameter identification for the linear 2-mass thermal model.

Two-stage strategy that avoids blind global optimization:

1. Regression (equation error). Because both states (winding and housing
   temperature) are measured, the model parameters enter the integrated
   ODE linearly. An ordinary least-squares fit recovers the five
   state-space entries in closed form -- fast, deterministic, and in the
   right basin. We use the *integral* form of the equations (cumulative
   trapezoid) rather than estimating derivatives, so measurement noise is
   smoothed rather than amplified.

2. Refinement (output error). The regression minimizes how well the params
   satisfy the equation at each instant; what we actually care about is how
   well a free-running simulation overlays the data. Because the OLS
   regressors are themselves noisy measurements, the regression is slightly
   biased, so we seed a single local least-squares solve that minimizes the
   simulated-trajectory RMSE. Starting in the right basin means one local
   solve -- no genetic/global search needed.
"""

from __future__ import annotations

from typing import Sequence, Union

import numpy as np
import numpy.typing as npt
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import least_squares

from .dataset import Trial
from .models import simulate_linear
from .params import ThermalParams

# Accept a single Trial or a collection of trials anywhere we take data.
Trials = Union[Trial, Sequence[Trial]]


def _as_list(trials: Trials) -> list[Trial]:
    """Normalize a single Trial or a sequence of Trials to a list."""
    if isinstance(trials, Trial):
        return [trials]
    return list(trials)


def identify_regression(trials: Trials) -> ThermalParams:
    """Estimate parameters by integral-form linear regression.

    Integrating each ODE over time gives, in rise-above-ambient coords
    (theta = T - T_ambient):

        theta_w(t) - theta_w(0) = A11*Iw + A12*Ih + B1*Iq
        theta_h(t) - theta_h(0) = A21*Iw + A22*Ih

    where Iw, Ih, Iq are the cumulative integrals of theta_w, theta_h, and
    q. The unknowns appear linearly, so two ordinary least-squares fits
    recover [A11, A12, B1] and [A21, A22]; these map to physical parameters
    in closed form. Multiple trials are stacked into one regression.

    Args:
        trials: One trial or a sequence of trials. Each must have both
            winding and housing temperatures measured.

    Returns:
        The identified ThermalParams.
    """
    trials = _as_list(trials)

    rows_w, targ_w = [], []  # winding-equation design rows and targets
    rows_h, targ_h = [], []  # housing-equation design rows and targets

    for tr in trials:
        # Temperature rise above ambient.
        theta_w = tr.Tw - tr.T_ambient
        theta_h = tr.Th - tr.T_ambient

        # Cumulative integrals (initial=0 keeps length aligned to t).
        Iw = cumulative_trapezoid(theta_w, tr.t, initial=0.0)
        Ih = cumulative_trapezoid(theta_h, tr.t, initial=0.0)
        Iq = cumulative_trapezoid(tr.q, tr.t, initial=0.0)

        # Winding eq: theta_w - theta_w[0] = A11*Iw + A12*Ih + B1*Iq
        rows_w.append(np.column_stack([Iw, Ih, Iq]))
        targ_w.append(theta_w - theta_w[0])

        # Housing eq: theta_h - theta_h[0] = A21*Iw + A22*Ih
        rows_h.append(np.column_stack([Iw, Ih]))
        targ_h.append(theta_h - theta_h[0])

    # Stack all trials into one regression per equation.
    Xw = np.vstack(rows_w)
    yw = np.concatenate(targ_w)
    Xh = np.vstack(rows_h)
    yh = np.concatenate(targ_h)

    # Ordinary least squares for each equation.
    (A11, A12, B1), *_ = np.linalg.lstsq(Xw, yw, rcond=None)
    (A21, A22), *_ = np.linalg.lstsq(Xh, yh, rcond=None)

    return ThermalParams.from_state_space(A11, A12, A21, A22, B1)


def refine_output_error(
    trials: Trials,
    params0: ThermalParams,
    weight_W: float = 0.8,
) -> ThermalParams:
    """Refine parameters by minimizing simulated-trajectory error.

    Runs a single local least-squares solve seeded by `params0`,
    minimizing a weighted sum of winding and housing squared error between
    the free-running simulation and the data. Parameters are optimized in
    log space to keep them positive and improve scaling across the orders
    of magnitude they span.

    Note: least_squares minimizes a sum of squares, so this minimizes a
    weighted mean-squared error (each channel normalized by its sample
    count so `weight_W` is a true relative weight). That is the natural
    least-squares analogue of the weighted-RMSE objective.

    Args:
        trials: One trial or a sequence of trials.
        params0: Initial parameters (typically from identify_regression).
        weight_W: Relative weight on winding error, in [0, 1]. The housing
            error gets weight (1 - weight_W).

    Returns:
        The refined ThermalParams.
    """
    trials = _as_list(trials)

    # Total samples per channel, for sample-count-independent weighting.
    n_w = sum(len(tr.Tw) for tr in trials)
    n_h = sum(len(tr.Th) for tr in trials)
    scale_w = np.sqrt(weight_W / n_w)
    scale_h = np.sqrt((1.0 - weight_W) / n_h)

    # Optimize log-params to enforce positivity and improve conditioning.
    # Guard against a degenerate (non-physical, <=0) regression seed -- which
    # can happen on badly misaligned data -- so log() stays finite.
    x0 = np.log(
        np.maximum(
            [params0.Rwa, params0.Rha, params0.Rwh, params0.Cw, params0.Ch],
            1e-6,
        )
    )

    def residuals(x: npt.NDArray) -> npt.NDArray:
        p = ThermalParams(*np.exp(x))
        parts = []
        for tr in trials:
            # Free-running sim from the measured initial temperatures.
            TW, TH = simulate_linear(
                p, tr.t, tr.q, tr.T_ambient, Tw0=tr.Tw[0], Th0=tr.Th[0]
            )
            parts.append(scale_w * (TW - tr.Tw))
            parts.append(scale_h * (TH - tr.Th))
        return np.concatenate(parts)

    result = least_squares(residuals, x0, method="trf")
    return ThermalParams(*np.exp(result.x))


# Generic physically-plausible parameters, used as a last-resort refine seed
# when the regression returns non-physical values on every trial.
_FALLBACK_SEED = ThermalParams(Rwa=10.0, Rha=10.0, Rwh=1.0, Cw=10.0, Ch=100.0)


def _is_physical(p: ThermalParams) -> bool:
    """True if all parameters are finite and positive."""
    vals = (p.Rwa, p.Rha, p.Rwh, p.Cw, p.Ch)
    return all(np.isfinite(v) and v > 0.0 for v in vals)


def _refine_seed(trials: list[Trial]) -> ThermalParams:
    """A physical starting point for the output-error refine.

    The integral-form regression can return non-physical parameters on a
    low-excitation or noisy trial, and stacking such a trial poisons a
    multi-trial regression. Refining from a non-physical seed is not just
    inaccurate -- near-zero resistances make the simulated system stiff, so
    the solver stalls. Prefer the combined regression when it's physical;
    otherwise fall back to the most-excited single trial's regression, then
    to a generic seed. The refine does the real fitting; it only needs a
    reasonable, physical starting point.
    """
    combined = identify_regression(trials)
    if _is_physical(combined):
        return combined
    # Most-excited trial first (largest winding temperature rise).
    for tr in sorted(trials, key=lambda t: -(t.Tw.max() - t.T_ambient)):
        single = identify_regression(tr)
        if _is_physical(single):
            return single
    return _FALLBACK_SEED


def fit(
    trials: Trials,
    weight_W: float = 0.8,
    refine: bool = True,
) -> ThermalParams:
    """Identify parameters: regression, then optional output-error refine.

    Args:
        trials: One trial or a sequence of trials.
        weight_W: Relative weight on winding error for the refine step.
        refine: If True, follow the regression with a local output-error
            solve. If False, return the regression estimate directly.

    Returns:
        The fitted ThermalParams.
    """
    trials = _as_list(trials)
    params0 = _refine_seed(trials)
    if refine:
        return refine_output_error(trials, params0, weight_W)
    return params0
