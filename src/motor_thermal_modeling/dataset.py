"""Shared data container for a single thermal-characterization trial.

A Trial bundles the time-aligned signals from one test: the heat input and
the measured winding and housing temperatures. Both the data pipeline
(producer) and the identification code (consumer) use this type.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True)
class Trial:
    """Time-aligned signals from one thermal-characterization test.

    A Trial is the common currency for fitting: any data source (compiled
    .mat, raw CSV pipeline, ...) produces one, and it can either be fit
    directly in memory or saved to disk and reloaded later to skip
    re-running ingestion.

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

    def save(self, path: str) -> None:
        """Save the trial to a compressed NumPy .npz file.

        Args:
            path: Output path. A .npz extension is added if missing.
        """
        np.savez(
            path,
            t=self.t,
            q=self.q,
            Tw=self.Tw,
            Th=self.Th,
            T_ambient=self.T_ambient,  # scalar stored as a 0-d array
        )

    @classmethod
    def load(cls, path: str) -> Trial:
        """Load a trial previously written by `save`.

        Args:
            path: Path to a .npz file produced by Trial.save.

        Returns:
            The reconstructed Trial.
        """
        d = np.load(path)
        return cls(
            t=d["t"],
            q=d["q"],
            Tw=d["Tw"],
            Th=d["Th"],
            T_ambient=float(d["T_ambient"]),
        )
