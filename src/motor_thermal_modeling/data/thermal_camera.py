"""Load AnalyzIR (Fotric thermal camera) ROI temperature timeseries CSVs.

The current export format has columns:
    Time, active.Avg. (?), inactive.Avg. (?), frame.Avg. (?)
where Time is an absolute datetime and the `(?)` indicates the temperature
unit is NOT recorded in the file (so it must be supplied). The active and
inactive winding-phase ROIs are combined into one effective winding
temperature; the frame ROI is the housing temperature.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import numpy.typing as npt
import pandas as pd

# Wye convention: effective winding temp = (active + 2*inactive)/3.
WYE_WINDING_WEIGHTS = {"active": 1.0, "inactive": 2.0}

# AnalyzIR timestamp format, e.g. "2024-03-11 16:00:30:205" (colon before ms).
_ANALYZIR_TIME_FMT = "%Y-%m-%d %H:%M:%S:%f"


@dataclass(frozen=True)
class TemperatureStream:
    """Winding and housing temperature timeseries from the thermal camera.

    Attributes:
        t: (n,) seconds from the start of the recording.
        winding: (n,) effective winding temperature [C].
        frame: (n,) housing/frame temperature [C].
    """

    t: npt.NDArray
    winding: npt.NDArray
    frame: npt.NDArray


def load_analyzir_csv(
    path: str,
    unit: str = "C",
    winding_weights: Optional[dict[str, float]] = None,
    frame_label: str = "frame",
) -> TemperatureStream:
    """Load an AnalyzIR ROI timeseries CSV into a TemperatureStream.

    Args:
        path: Path to the AnalyzIR CSV.
        unit: Temperature unit of the file, "C" or "F" (the export omits it).
        winding_weights: ROI weights for the effective winding temperature,
            e.g. {"active": 1.0, "inactive": 2.0}. Defaults to the Wye
            convention (active + 2*inactive)/3.
        frame_label: Column-name prefix identifying the housing/frame ROI.

    Returns:
        A TemperatureStream with time (seconds from start), winding, and
        frame temperatures in Celsius.
    """
    if winding_weights is None:
        winding_weights = WYE_WINDING_WEIGHTS

    df = pd.read_csv(path)

    # First column is the timestamp -> seconds from the first sample.
    times = pd.to_datetime(df[df.columns[0]], format=_ANALYZIR_TIME_FMT)
    t = (times - times.iloc[0]).dt.total_seconds().to_numpy()

    # Weighted average of the winding-phase ROI columns.
    total = sum(winding_weights.values())
    winding = np.zeros(len(t))
    for label, weight in winding_weights.items():
        mask = df.columns.str.startswith(label)
        assert mask.any(), f"No column starting with '{label}' in {path}."
        winding += weight * df.loc[:, mask].to_numpy().mean(axis=1)
    winding /= total

    # Housing/frame ROI column(s).
    frame_mask = df.columns.str.startswith(frame_label)
    assert frame_mask.any(), f"No column starting with '{frame_label}'."
    frame = df.loc[:, frame_mask].to_numpy().mean(axis=1)

    # Convert to Celsius if needed.
    if unit.upper() == "F":
        winding = (winding - 32.0) * 5.0 / 9.0
        frame = (frame - 32.0) * 5.0 / 9.0
    elif unit.upper() != "C":
        raise ValueError(f"unit must be 'C' or 'F', got {unit!r}")

    return TemperatureStream(t=t, winding=winding, frame=frame)
