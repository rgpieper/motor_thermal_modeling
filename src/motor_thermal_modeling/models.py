"""Simulation of the lumped-parameter motor thermal models.

`simulate_linear` integrates the 2-mass RC model with a prescribed heat
input Q (= I^2 * R), treating the system as linear time-invariant. This is
the model used for parameter fitting, since characterization tests measure
current and voltage directly (so Q is known and resistance need not be
modeled).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import numpy.typing as npt
from scipy import signal
from scipy.integrate import solve_ivp

from .params import MotorConstants, ThermalParams


def simulate_linear(
    params: ThermalParams,
    t: npt.ArrayLike,
    q: npt.ArrayLike,
    T_ambient: float,
    Tw0: Optional[float] = None,
    Th0: Optional[float] = None,
) -> tuple[npt.NDArray, npt.NDArray]:
    """Simulate winding and housing temperature under a heat input.

    Solves the linear 2-mass model as an LTI state-space system over the
    provided time vector. Initial temperatures default to ambient (zero
    temperature rise).

    Args:
        params: Thermal parameters of the model.
        t: (n,) time vector [s], strictly increasing.
        q: (n,) heat input vector [W] (I^2 * R) aligned to t.
        T_ambient: Scalar ambient temperature [C].
        Tw0: Initial winding temperature [C]. Defaults to T_ambient.
        Th0: Initial housing temperature [C]. Defaults to T_ambient.

    Returns:
        TW: (n,) winding temperature [C] aligned to t.
        TH: (n,) housing temperature [C] aligned to t.
    """
    t = np.asarray(t, dtype=float)
    q = np.asarray(q, dtype=float)

    A, B = params.state_space()
    C = np.eye(2)            # observe both states directly
    D = np.zeros((2, 1))
    sys = signal.StateSpace(A, B, C, D)

    # Default initial conditions to ambient (no initial temperature rise).
    if Tw0 is None:
        Tw0 = T_ambient
    if Th0 is None:
        Th0 = T_ambient

    # State is rise above ambient, so subtract ambient from initial temps.
    x0 = np.array([Tw0 - T_ambient, Th0 - T_ambient])

    # lsim integrates the LTI system with input q over time vector t.
    _, y, _ = signal.lsim(sys, U=q, T=t, X0=x0)

    # Add ambient back to recover absolute temperatures.
    TW = y[:, 0] + T_ambient
    TH = y[:, 1] + T_ambient
    return TW, TH


def nonlinear_ode(
    params: ThermalParams,
    motor: MotorConstants,
    current_at: "callable",
    T_ambient: float,
):
    """Build the nonlinear-model right-hand side dx/dt = f(t, [Tw, Th]).

    Shared by `simulate_nonlinear` and the operational-limits code so the
    model physics (temperature-dependent heat input, node balances) lives in
    one place.

    Args:
        params: Thermal parameters.
        motor: Winding-resistance constants (Rw0, alpha, T_ref).
        current_at: Callable mapping time [s] -> current [A].
        T_ambient: Ambient temperature [C].

    Returns:
        A function ode(time, x) -> [dTw/dt, dTh/dt] in absolute temperatures.
    """
    def ode(time: float, x: npt.NDArray) -> list[float]:
        Tw, Th = x
        # Temperature-dependent winding resistance and resulting heat input.
        Rw = motor.Rw0 * (1.0 + motor.alpha * (Tw - motor.T_ref))
        Qin = current_at(time) ** 2 * Rw
        # Heat flows out of the winding to ambient and to the housing.
        Qwa = (Tw - T_ambient) / params.Rwa
        Qwh = (Tw - Th) / params.Rwh
        Qha = (Th - T_ambient) / params.Rha
        dTw = (Qin - Qwa - Qwh) / params.Cw
        dTh = (Qwh - Qha) / params.Ch
        return [dTw, dTh]

    return ode


def simulate_nonlinear(
    params: ThermalParams,
    motor: MotorConstants,
    t: npt.ArrayLike,
    current: npt.ArrayLike,
    T_ambient: float,
    Tw0: Optional[float] = None,
    Th0: Optional[float] = None,
    rtol: float = 1e-6,
    atol: float = 1e-8,
) -> tuple[npt.NDArray, npt.NDArray]:
    """Simulate winding/housing temperature under a current input.

    Unlike the linear model, the input is motor current and the heat into the
    winding is computed internally from the temperature-dependent winding
    resistance Rw(Tw) = Rw0 * (1 + alpha * (Tw - T_ref)), so Q = I^2 * Rw(Tw)
    rises as the winding heats. This is the model for operational forecasting
    (the linear model is for fitting). Solved as an ODE (scipy solve_ivp).

    Args:
        params: Thermal parameters of the model.
        motor: Known winding-resistance constants (Rw0, alpha, T_ref).
        t: (n,) time vector [s], strictly increasing.
        current: Motor current [A] -- a scalar (constant) or an (n,) array
            aligned to t.
        T_ambient: Scalar ambient temperature [C].
        Tw0: Initial winding temperature [C]. Defaults to T_ambient.
        Th0: Initial housing temperature [C]. Defaults to T_ambient.
        rtol: Relative tolerance for the ODE solver.
        atol: Absolute tolerance for the ODE solver.

    Returns:
        TW: (n,) winding temperature [C] aligned to t.
        TH: (n,) housing temperature [C] aligned to t.
    """
    t = np.asarray(t, dtype=float)
    current = np.asarray(current, dtype=float)

    if Tw0 is None:
        Tw0 = T_ambient
    if Th0 is None:
        Th0 = T_ambient

    def current_at(time: float) -> float:
        # Constant current, or interpolate the timeseries (0 outside range).
        if current.ndim == 0:
            return float(current)
        return float(np.interp(time, t, current, left=0.0, right=0.0))

    ode = nonlinear_ode(params, motor, current_at, T_ambient)

    sol = solve_ivp(
        ode,
        (t[0], t[-1]),
        [Tw0, Th0],
        t_eval=t,            # return the solution at the input time points
        rtol=rtol,
        atol=atol,
    )
    return sol.y[0], sol.y[1]
