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

from .params import ThermalParams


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
