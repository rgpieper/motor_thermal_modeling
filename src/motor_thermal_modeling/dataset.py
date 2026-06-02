"""Shared data container for a single thermal-characterization trial.

A Trial bundles the time-aligned signals from one test: the heat input and
the measured winding and housing temperatures. Both the data pipeline
(producer) and the identification code (consumer) use this type.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy.typing as npt


@dataclass(frozen=True)
class Trial:
    """Time-aligned signals from one thermal-characterization test.

    All arrays share the same length and time base.

    Attributes:
        t: (n,) time vector [s], strictly increasing.
        q: (n,) heat input [W] (I^2 * R), aligned to t.
        Tw: (n,) measured winding temperature [C].
        Th: (n,) measured housing temperature [C].
        T_ambient: Scalar ambient temperature [C].
    """

    t: npt.NDArray
    q: npt.NDArray
    Tw: npt.NDArray
    Th: npt.NDArray
    T_ambient: float
