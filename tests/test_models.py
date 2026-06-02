"""Validation tests for the linear thermal model and parameter recovery.

These tests check the simulator against properties we can derive
independently of the implementation (analytic equilibrium, energy decay)
and check that the state-space round-trip used by fitting is exact.
"""

import numpy as np

from motor_thermal_modeling.models import simulate_linear
from motor_thermal_modeling.params import ThermalParams

# Representative parameters (order-of-magnitude realistic for a small motor).
PARAMS = ThermalParams(Rwa=20.0, Rha=20.0, Rwh=0.1, Cw=10.0, Ch=150.0)


def test_state_space_roundtrip():
    """from_state_space exactly inverts state_space.

    The fitter identifies the state-space entries by regression, then maps
    them back to physical parameters with from_state_space. If this inverse
    weren't exact, every fit would carry a conversion error. We go
    params -> (A, B) -> params and require we land back where we started.
    """
    A, B = PARAMS.state_space()
    recovered = ThermalParams.from_state_space(
        A11=A[0, 0], A12=A[0, 1], A21=A[1, 0], A22=A[1, 1], B1=B[0, 0]
    )
    for name in ("Rwa", "Rha", "Rwh", "Cw", "Ch"):
        assert np.isclose(getattr(recovered, name), getattr(PARAMS, name))


def test_steady_state_matches_analytic():
    """Long constant-heat sim converges to the analytic equilibrium.

    At steady state dx/dt = 0, so A*x_ss + B*Q = 0  ->  x_ss = -A^-1 B Q.
    This is independent of how the ODE is integrated, so it's a clean check
    that the dynamics settle to the physically correct temperatures. We run
    well past the slowest time constant (~Rha*Ch) and compare the final
    sample to the closed-form equilibrium.
    """
    T_ambient = 25.0
    Q = 50.0
    # Integrate far beyond the slowest time constant so we reach steady state.
    t = np.linspace(0.0, 60_000.0, 60_001)
    q = np.full_like(t, Q)

    TW, TH = simulate_linear(PARAMS, t, q, T_ambient)

    A, B = PARAMS.state_space()
    x_ss = -np.linalg.solve(A, B.flatten() * Q)  # analytic equilibrium rise
    assert np.isclose(TW[-1], x_ss[0] + T_ambient, rtol=1e-3)
    assert np.isclose(TH[-1], x_ss[1] + T_ambient, rtol=1e-3)


def test_decays_to_ambient_with_no_input():
    """With no heat input, an initially hot motor cools to ambient.

    Set Q = 0 but start both masses above ambient. The system is stable
    (passive RC network), so all temperature rise must decay to zero,
    leaving both temperatures at ambient. This catches sign errors that
    would otherwise let the model heat up on its own.
    """
    T_ambient = 25.0
    t = np.linspace(0.0, 60_000.0, 60_001)
    q = np.zeros_like(t)

    TW, TH = simulate_linear(
        PARAMS, t, q, T_ambient, Tw0=80.0, Th0=60.0
    )
    assert np.isclose(TW[-1], T_ambient, atol=1e-2)
    assert np.isclose(TH[-1], T_ambient, atol=1e-2)


def test_winding_hotter_than_housing_under_heating():
    """Heat enters at the windings, so windings lead the housing.

    Physically, the winding node is driven directly by Q and couples to
    the housing through Rwh, so at steady state the winding must be hotter
    than the housing, which must be hotter than ambient. A basic ordering
    sanity check on the topology.
    """
    T_ambient = 25.0
    Q = 50.0
    t = np.linspace(0.0, 60_000.0, 60_001)
    q = np.full_like(t, Q)

    TW, TH = simulate_linear(PARAMS, t, q, T_ambient)
    assert TW[-1] > TH[-1] > T_ambient
