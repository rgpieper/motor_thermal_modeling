"""Operational current limits derived from a fitted thermal model.

Given a fitted ThermalParams + measured MotorConstants and a safe winding
temperature, this module computes:

- continuous_current: the current the winding can carry indefinitely without
  exceeding the safe temperature (closed form -- no simulation needed).
- time_to_failure: how long a constant current takes to drive the winding to
  the safe temperature (from a cold start by default).
- capability_curve: time-to-failure swept over a range of currents -- the
  thermal capability (I-t) curve.
- peak_current: the largest current whose time-to-failure equals a given
  duration (inverts the capability curve).

The transient quantities use the nonlinear (current-input) model, so the
temperature-dependent winding resistance is accounted for.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import numpy.typing as npt
from scipy.integrate import solve_ivp

from .models import nonlinear_ode
from .params import MotorConstants, ThermalParams

# Default integration horizon for time-to-failure [s] (10 hours). Currents
# at or below the continuous rating never fail and return infinity.
_DEFAULT_T_MAX = 36_000.0


def winding_to_ambient_resistance(params: ThermalParams) -> float:
    """Steady-state winding-to-ambient thermal resistance [C/W].

    At steady state the housing capacitance drops out, leaving the direct
    winding->ambient path (Rwa) in parallel with the winding->housing->ambient
    path (Rwh + Rha).
    """
    return 1.0 / (1.0 / params.Rwa + 1.0 / (params.Rwh + params.Rha))


def continuous_current(
    params: ThermalParams,
    motor: MotorConstants,
    T_safe: float,
    T_ambient: float,
) -> float:
    """Continuous current rating: steady winding temperature equals T_safe.

    Closed form from the steady-state heat balance
    I^2 * Rw(T_safe) = (T_safe - T_ambient) / R_wa, with the
    temperature-dependent resistance Rw(T_safe).

    Args:
        params: Fitted thermal parameters.
        motor: Winding-resistance constants (Rw0, alpha, T_ref).
        T_safe: Safe (maximum) winding temperature [C].
        T_ambient: Ambient temperature [C].

    Returns:
        The continuous current rating [A].
    """
    R_wa = winding_to_ambient_resistance(params)
    Rw_safe = motor.Rw0 * (1.0 + motor.alpha * (T_safe - motor.T_ref))
    return math.sqrt((T_safe - T_ambient) / (R_wa * Rw_safe))


def runaway_current(
    params: ThermalParams,
    motor: MotorConstants,
) -> float:
    """Thermal-runaway current: above this no finite steady state exists.

    Because Rw rises with temperature, beyond this current the winding's heat
    generation outpaces dissipation for all temperatures. It lies above the
    continuous rating; surfaced as a physical ceiling.
    """
    R_wa = winding_to_ambient_resistance(params)
    return math.sqrt(1.0 / (R_wa * motor.Rw0 * motor.alpha))


def time_to_failure(
    params: ThermalParams,
    motor: MotorConstants,
    current: float,
    T_safe: float,
    T_ambient: float,
    Tw0: Optional[float] = None,
    Th0: Optional[float] = None,
    t_max: float = _DEFAULT_T_MAX,
    rtol: float = 1e-6,
    atol: float = 1e-8,
) -> float:
    """Time for a constant current to drive the winding to T_safe.

    Integrates the nonlinear model and stops exactly when the winding crosses
    T_safe (a terminal ODE event). Returns infinity if the winding never
    reaches T_safe within t_max (i.e. current at/below the continuous rating).

    Args:
        params: Fitted thermal parameters.
        motor: Winding-resistance constants.
        current: Constant applied current [A].
        T_safe: Safe winding temperature [C].
        T_ambient: Ambient temperature [C].
        Tw0: Initial winding temperature [C]. Defaults to T_ambient.
        Th0: Initial housing temperature [C]. Defaults to T_ambient.
        t_max: Integration horizon [s].
        rtol: Relative solver tolerance.
        atol: Absolute solver tolerance.

    Returns:
        Time to reach T_safe [s], or math.inf if not reached within t_max.
    """
    if Tw0 is None:
        Tw0 = T_ambient
    if Th0 is None:
        Th0 = T_ambient
    if Tw0 >= T_safe:
        return 0.0  # already at/over the limit

    ode = nonlinear_ode(params, motor, lambda _t: current, T_ambient)

    def reached(time: float, x: npt.NDArray) -> float:
        return x[0] - T_safe  # winding temperature crosses T_safe

    reached.terminal = True
    reached.direction = 1  # only a rising crossing counts

    sol = solve_ivp(
        ode, (0.0, t_max), [Tw0, Th0],
        events=reached, rtol=rtol, atol=atol,
    )
    if sol.t_events[0].size > 0:
        return float(sol.t_events[0][0])
    return math.inf


def capability_curve(
    params: ThermalParams,
    motor: MotorConstants,
    currents: npt.ArrayLike,
    T_safe: float,
    T_ambient: float,
    Tw0: Optional[float] = None,
    Th0: Optional[float] = None,
    t_max: float = _DEFAULT_T_MAX,
) -> tuple[npt.NDArray, npt.NDArray]:
    """Time-to-failure for each current -- the thermal capability curve.

    Args:
        params: Fitted thermal parameters.
        motor: Winding-resistance constants.
        currents: Currents to evaluate [A].
        T_safe: Safe winding temperature [C].
        T_ambient: Ambient temperature [C].
        Tw0: Initial winding temperature [C]. Defaults to T_ambient.
        Th0: Initial housing temperature [C]. Defaults to T_ambient.
        t_max: Integration horizon [s].

    Returns:
        (currents, times): the input currents and their times-to-failure [s]
        (math.inf where the current never reaches T_safe).
    """
    currents = np.asarray(currents, dtype=float)
    times = np.array([
        time_to_failure(
            params, motor, float(I), T_safe, T_ambient, Tw0, Th0, t_max
        )
        for I in currents
    ])
    return currents, times


def peak_current(
    params: ThermalParams,
    motor: MotorConstants,
    duration: float,
    T_safe: float,
    T_ambient: float,
    Tw0: Optional[float] = None,
    Th0: Optional[float] = None,
    i_max: Optional[float] = None,
    tol: float = 1e-3,
) -> float:
    """Largest current whose time-to-failure equals `duration`.

    Time-to-failure decreases monotonically with current, so this bisects on
    current between the continuous rating (infinite time) and `i_max`.

    Args:
        params: Fitted thermal parameters.
        motor: Winding-resistance constants.
        duration: Allowed time at the peak current [s].
        T_safe: Safe winding temperature [C].
        T_ambient: Ambient temperature [C].
        Tw0: Initial winding temperature [C]. Defaults to T_ambient.
        Th0: Initial housing temperature [C]. Defaults to T_ambient.
        i_max: Upper bracket for the search [A]. Defaults to 5x continuous.
        tol: Current resolution to converge to [A].

    Returns:
        The peak current [A] sustainable for `duration`.
    """
    lo = continuous_current(params, motor, T_safe, T_ambient)
    hi = i_max if i_max is not None else 5.0 * lo

    # Only integrate as far as we need to decide vs the target duration.
    horizon = duration * 1.05

    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        t_fail = time_to_failure(
            params, motor, mid, T_safe, T_ambient, Tw0, Th0, t_max=horizon
        )
        if t_fail > duration:  # too slow -> can push current higher
            lo = mid
        else:                  # fails too soon -> back current off
            hi = mid
    return 0.5 * (lo + hi)


def plot_capability_curve(
    params: ThermalParams,
    motor: MotorConstants,
    T_safe: float,
    T_ambient: float,
    currents: Optional[npt.ArrayLike] = None,
    n: int = 50,
    Tw0: Optional[float] = None,
    Th0: Optional[float] = None,
    t_max: float = _DEFAULT_T_MAX,
):
    """Plot time-to-failure vs current (the thermal capability curve).

    Marks the continuous rating (vertical asymptote). If `currents` is not
    given, sweeps from just above the continuous rating up to ~3x it.

    Args:
        params: Fitted thermal parameters.
        motor: Winding-resistance constants.
        T_safe: Safe winding temperature [C].
        T_ambient: Ambient temperature [C].
        currents: Currents to evaluate [A]; auto-generated if None.
        n: Number of currents when auto-generating.
        Tw0: Initial winding temperature [C]. Defaults to T_ambient.
        Th0: Initial housing temperature [C]. Defaults to T_ambient.
        t_max: Integration horizon [s].

    Returns:
        The matplotlib Figure.
    """
    import matplotlib.pyplot as plt

    i_cont = continuous_current(params, motor, T_safe, T_ambient)
    if currents is None:
        currents = np.linspace(1.02 * i_cont, 3.0 * i_cont, n)

    currents, times = capability_curve(
        params, motor, currents, T_safe, T_ambient, Tw0, Th0, t_max
    )
    finite = np.isfinite(times)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(currents[finite], times[finite], color="#D95319", lw=1.5)
    ax.axvline(
        i_cont, color="k", ls="--", lw=1.0,
        label=f"continuous rating = {i_cont:.2f} A",
    )
    ax.set_yscale("log")
    ax.set_xlabel("Applied current (A)")
    ax.set_ylabel("Time to reach $T_{safe}$ (s)")
    ax.set_title(
        f"Thermal capability  ($T_{{safe}}$={T_safe:g}C, "
        f"$T_{{amb}}$={T_ambient:g}C)"
    )
    ax.legend()
    fig.tight_layout()
    return fig
