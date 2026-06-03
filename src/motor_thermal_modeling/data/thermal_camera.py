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

# Effective winding temperature = spatial average of the phase ROIs under a
# DC line-to-line characterization test. The weighting depends on winding
# topology:
#   Delta: 1 hot direct phase + 2 cooler series phases -> (active+2*inactive)/3
#   Wye:   2 energized phases + 1 unenergized phase    -> (2*active+inactive)/3
DELTA_WINDING_WEIGHTS = {"active": 1.0, "inactive": 2.0}
WYE_WINDING_WEIGHTS = {"active": 2.0, "inactive": 1.0}

# AnalyzIR timestamp format, e.g. "2024-03-11 16:00:30:205" (colon before ms).
_ANALYZIR_TIME_FMT = "%Y-%m-%d %H:%M:%S:%f"


def _roi_average(df: pd.DataFrame, label: str, path: str) -> npt.NDArray:
    """Average the ROI column(s) whose name starts with `label`.

    Matching is by prefix, so it ignores the export suffix
    (e.g. ".Avg. (?)") and only depends on the ROI name. ROI names are
    user-assigned in AnalyzIR, so this raises a clear error -- listing the
    available columns -- when the expected name isn't present, rather than
    guessing synonyms.
    """
    mask = df.columns.str.startswith(label)
    if not mask.any():
        raise ValueError(
            f"No ROI column starting with {label!r} in {path}. "
            f"Available columns: {list(df.columns)}. Pass winding_weights "
            f"and/or frame_label to match your ROI names."
        )
    return df.loc[:, mask].to_numpy().mean(axis=1)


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
            e.g. {"active": 1.0, "inactive": 2.0}. Defaults to the Delta
            convention (active + 2*inactive)/3; pass WYE_WINDING_WEIGHTS for
            Wye-wound motors.
        frame_label: Column-name prefix identifying the housing/frame ROI.

    Returns:
        A TemperatureStream with time (seconds from start), winding, and
        frame temperatures in Celsius.
    """
    if winding_weights is None:
        winding_weights = DELTA_WINDING_WEIGHTS

    df = pd.read_csv(path)

    # First column is the timestamp -> seconds from the first sample.
    times = pd.to_datetime(df[df.columns[0]], format=_ANALYZIR_TIME_FMT)
    t = (times - times.iloc[0]).dt.total_seconds().to_numpy()

    # Weighted average of the winding-phase ROI columns.
    total = sum(winding_weights.values())
    winding = np.zeros(len(t))
    for label, weight in winding_weights.items():
        winding += weight * _roi_average(df, label, path)
    winding /= total

    # Housing/frame ROI column(s).
    frame = _roi_average(df, frame_label, path)

    # Convert to Celsius if needed.
    if unit.upper() == "F":
        winding = (winding - 32.0) * 5.0 / 9.0
        frame = (frame - 32.0) * 5.0 / 9.0
    elif unit.upper() != "C":
        raise ValueError(f"unit must be 'C' or 'F', got {unit!r}")

    return TemperatureStream(t=t, winding=winding, frame=frame)
