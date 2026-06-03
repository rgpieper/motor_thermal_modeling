"""Validation tests for the nonlinear (current-input) thermal model.

The nonlinear model is harder to check against a closed form, so the main
test pins it to the already-validated linear model in the regime where they
must agree (constant winding resistance), then checks the nonlinear feedback
and energy decay separately.
"""

import numpy as np

from motor_thermal_modeling.models import simulate_linear, simulate_nonlinear
from motor_thermal_modeling.params import MotorConstants, ThermalParams

PARAMS = ThermalParams(Rwa=20.0, Rha=18.0, Rwh=0.15, Cw=12.0, Ch=140.0)
T_AMBIENT = 25.0
RW0 = 0.15           # [Ohm] winding resistance at T_ref
T_REF = 25.0
CURRENT = 8.0        # [A]


def test_nonlinear_reduces_to_linear_when_alpha_zero():
    """With constant resistance, the nonlinear model matches the linear one.

    Setting alpha=0 makes Rw constant (=Rw0), so a constant current gives a
    constant heat q = I^2 * Rw0. The current-input nonlinear model must then
    produce the same trajectory as the heat-input linear model driven by that
    q. Agreement here exercises the full nonlinear ODE against known-good
    code; any remaining difference is just solver tolerance.
    """
    t = np.linspace(0.0, 4000.0, 2001)
    motor = MotorConstants(Rw0=RW0, alpha=0.0, T_ref=T_REF)

    TW_nl, TH_nl = simulate_nonlinear(PARAMS, motor, t, CURRENT, T_AMBIENT)

    q = CURRENT**2 * RW0  # constant heat equivalent
    TW_lin, TH_lin = simulate_linear(PARAMS, t, np.full_like(t, q), T_AMBIENT)

    assert np.allclose(TW_nl, TW_lin, atol=0.05)
    assert np.allclose(TH_nl, TH_lin, atol=0.05)


def test_higher_alpha_gives_hotter_winding():
    """Positive temperature coefficient makes the winding run hotter.

    With alpha>0 the resistance rises as the winding heats, so the heat input
    I^2*Rw grows with temperature (positive feedback). The steady winding
    temperature must therefore exceed the alpha=0 case for the same current.
    This checks the sign of the temperature-dependent-resistance term.
    """
    t = np.linspace(0.0, 30_000.0, 3001)  # long enough to near steady state

    TW0, _ = simulate_nonlinear(
        PARAMS, MotorConstants(RW0, 0.0, T_REF), t, CURRENT, T_AMBIENT
    )
    TWa, _ = simulate_nonlinear(
        PARAMS, MotorConstants(RW0, 0.004, T_REF), t, CURRENT, T_AMBIENT
    )

    assert TWa[-1] > TW0[-1]


def test_decays_to_ambient_with_no_current():
    """With no current there is no heat, so a hot motor cools to ambient.

    Current = 0 means Q = 0, so an initially hot winding and housing must
    both relax to ambient. Catches sign errors that would let the model heat
    up on its own.
    """
    t = np.linspace(0.0, 60_000.0, 3001)
    motor = MotorConstants(RW0, 0.004, T_REF)

    TW, TH = simulate_nonlinear(
        PARAMS, motor, t, 0.0, T_AMBIENT, Tw0=80.0, Th0=60.0
    )

    assert np.isclose(TW[-1], T_AMBIENT, atol=0.5)
    assert np.isclose(TH[-1], T_AMBIENT, atol=0.5)
