"""Parameter containers for the lumped-parameter motor thermal models.

The primary model is a 2-mass RC network (windings + housing). This module
holds the thermal parameters and the conversions between physical parameters
and the state-space matrices used for simulation and identification.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True)
class ThermalParams:
    """Thermal parameters of the 2-mass RC motor model.

    Attributes:
        Rwa: Winding-to-ambient thermal resistance [C/W].
        Rha: Housing-to-ambient thermal resistance [C/W].
        Rwh: Winding-to-housing thermal resistance [C/W].
        Cw: Winding thermal capacitance [J/C].
        Ch: Housing thermal capacitance [J/C].
    """

    Rwa: float
    Rha: float
    Rwh: float
    Cw: float
    Ch: float

    def state_space(self) -> tuple[npt.NDArray, npt.NDArray]:
        """Build the continuous-time state-space (A, B) matrices.

        The state is temperature rise above ambient,
        x = [Tw - Ta; Th - Ta], with heat input u = Q applied at the
        winding node. Working in rise-above-ambient coordinates makes the
        system linear time-invariant with a constant input matrix.

        Returns:
            A: (2, 2) state matrix.
            B: (2, 1) input matrix.
        """
        # Winding node: dTw/dt = (1/Cw)(Q - (Tw-Ta)/Rwa - (Tw-Th)/Rwh)
        # Housing node: dTh/dt = (1/Ch)((Tw-Th)/Rwh - (Th-Ta)/Rha)
        A11 = -(1.0 / self.Rwa + 1.0 / self.Rwh) / self.Cw
        A12 = 1.0 / (self.Rwh * self.Cw)
        A21 = 1.0 / (self.Rwh * self.Ch)
        A22 = -(1.0 / self.Rha + 1.0 / self.Rwh) / self.Ch

        A = np.array([[A11, A12], [A21, A22]])
        B = np.array([[1.0 / self.Cw], [0.0]])  # heat enters winding only
        return A, B

    @classmethod
    def from_state_space(
        cls,
        A11: float,
        A12: float,
        A21: float,
        A22: float,
        B1: float,
    ) -> ThermalParams:
        """Recover physical parameters from identified state-space entries.

        This is the closed-form inverse of `state_space`, used by the
        regression-based identification: a linear fit estimates the five
        numbers A11, A12, A21, A22, B1 (= 1/Cw), and this maps them back to
        the five physical parameters.

        Args:
            A11: State-matrix entry [1/s].
            A12: State-matrix entry [1/s].
            A21: State-matrix entry [1/s].
            A22: State-matrix entry [1/s].
            B1: Input-matrix entry = 1/Cw [C/J].

        Returns:
            The recovered ThermalParams.
        """
        Cw = 1.0 / B1                       # from B1 = 1/Cw
        Rwh = 1.0 / (A12 * Cw)              # from A12 = 1/(Rwh*Cw)
        Rwa = 1.0 / (-A11 * Cw - 1.0 / Rwh)  # from A11 def, solve 1/Rwa
        Ch = 1.0 / (A21 * Rwh)             # from A21 = 1/(Rwh*Ch)
        Rha = 1.0 / (-A22 * Ch - 1.0 / Rwh)  # from A22 def, solve 1/Rha
        return cls(Rwa=Rwa, Rha=Rha, Rwh=Rwh, Cw=Cw, Ch=Ch)


@dataclass(frozen=True)
class MotorConstants:
    """Known (measured) electrical constants for the nonlinear model.

    These describe the temperature-dependent winding resistance and are
    measured per motor, not fit. Used only by the nonlinear (current-input)
    model to compute Rw(Tw) = Rw0 * (1 + alpha * (Tw - T_ref)).

    Attributes:
        Rw0: Winding resistance at T_ref [Ohm].
        alpha: Thermal coefficient of resistance [1/C]. Defaults to copper
            (0.00393), which most motor windings are; override if needed.
        T_ref: Reference temperature at which Rw0 was measured [C]. Defaults
            to 25 (room temperature).
    """

    Rw0: float
    alpha: float = 0.00393  # copper TCR [1/C]
    T_ref: float = 25.0
