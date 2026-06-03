"""Tests for operational current limits derived from the nonlinear model.

The continuous-rating test cross-checks the closed-form formula against a
long nonlinear simulation; the others check the transient time-to-failure
behavior and the peak-current inversion.
"""

import math

import matplotlib

matplotlib.use("Agg")  # headless: no display needed for the plotting smoke test
import numpy as np
import pytest

from motor_thermal_modeling.limits import (
    capability_curve,
    continuous_current,
    peak_current,
    plot_capability_curve,
    time_to_failure,
)
from motor_thermal_modeling.models import simulate_nonlinear
from motor_thermal_modeling.params import MotorConstants, ThermalParams

PARAMS = ThermalParams(Rwa=20.0, Rha=18.0, Rwh=0.15, Cw=12.0, Ch=140.0)
MOTOR = MotorConstants(Rw0=0.15, alpha=0.004, T_ref=25.0)
T_SAFE = 120.0
T_AMBIENT = 25.0


def test_continuous_current_holds_steady_at_safe():
    """Simulating at the continuous rating settles the winding at T_safe.

    `continuous_current` comes from the steady-state heat balance solved
    algebraically. Driving the nonlinear ODE at that current for many time
    constants must converge the winding to T_safe -- if the formula and the
    model disagree, this fails.
    """
    i_cont = continuous_current(PARAMS, MOTOR, T_SAFE, T_AMBIENT)
    t = np.linspace(0.0, 50_000.0, 501)  # >> slowest time constant
    TW, _ = simulate_nonlinear(PARAMS, MOTOR, t, i_cont, T_AMBIENT)
    assert np.isclose(TW[-1], T_SAFE, atol=1.0)


def test_below_continuous_never_reaches_safe():
    """Below the continuous rating, the winding never reaches T_safe.

    At 95% of the continuous current the steady winding temperature is below
    T_safe, so time-to-failure must be infinite (never crosses within the
    horizon). Confirms the curve's asymptote.
    """
    i_cont = continuous_current(PARAMS, MOTOR, T_SAFE, T_AMBIENT)
    t_fail = time_to_failure(PARAMS, MOTOR, 0.95 * i_cont, T_SAFE, T_AMBIENT)
    assert math.isinf(t_fail)


def test_above_continuous_fails_and_monotonic():
    """Above the continuous rating, failure is finite and sooner at higher I.

    More current deposits more heat, so the winding reaches T_safe faster.
    Checks both that time-to-failure is finite above the rating and that it
    decreases monotonically with current.
    """
    i_cont = continuous_current(PARAMS, MOTOR, T_SAFE, T_AMBIENT)
    currents = np.array([1.2, 1.5, 2.0]) * i_cont
    _, times = capability_curve(PARAMS, MOTOR, currents, T_SAFE, T_AMBIENT)

    assert np.all(np.isfinite(times))
    assert times[0] > times[1] > times[2]


def test_peak_current_inverts_curve():
    """peak_current(duration) yields a current that fails at that duration.

    The peak current for a given duration is the inverse of the capability
    curve. Re-simulating at the returned current should reach T_safe at
    approximately the requested duration.
    """
    duration = 300.0
    i_peak = peak_current(PARAMS, MOTOR, duration, T_SAFE, T_AMBIENT)
    t_fail = time_to_failure(PARAMS, MOTOR, i_peak, T_SAFE, T_AMBIENT)
    assert abs(t_fail - duration) / duration < 0.05


def test_plot_capability_curve_smoke():
    """The plot builds in each axis mode and validates its inputs.

    A plotting function can't assert visual content, but this confirms it
    produces a Figure for the current/torque/both axis modes without error,
    and that the torque axis requires a torque constant. Kept fast with a
    short time window and few points.
    """
    import matplotlib.pyplot as plt

    common = dict(min_time=10.0, max_time=60.0, n=4)
    assert plot_capability_curve(
        PARAMS, MOTOR, T_SAFE, T_AMBIENT, **common
    ) is not None
    assert plot_capability_curve(
        PARAMS, MOTOR, T_SAFE, T_AMBIENT,
        torque_constant=0.15, axis="both", **common,
    ) is not None
    assert plot_capability_curve(
        PARAMS, MOTOR, T_SAFE, T_AMBIENT,
        torque_constant=0.15, axis="torque", **common,
    ) is not None
    # Torque axis without a torque constant is an error.
    with pytest.raises(ValueError):
        plot_capability_curve(
            PARAMS, MOTOR, T_SAFE, T_AMBIENT, axis="torque", **common
        )
    plt.close("all")
