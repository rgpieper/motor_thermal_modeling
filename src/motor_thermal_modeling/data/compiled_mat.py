"""Loader for compiled thermal-test .mat files.

The legacy MATLAB pipeline (compileData_thermalTest.m) produced "compiled"
.mat files: a single struct holding all signals already synchronized and
interpolated to a common time grid. Unlike the raw DAQ timetable .mat files
(opaque MCOS objects), these are plain structs that scipy reads directly, so
they convert straight into a model-ready Trial.

Compiled struct fields:
    t, active, inactive, frame, voltage, resistance, q   (all (n,) arrays)
    ambient                                              (scalar)
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.io import loadmat

from ..dataset import Trial

# Default ROI weighting that averages the active/inactive winding-phase ROIs
# into one effective winding temperature: (active + 2*inactive) / 3, the
# Wye-wound convention from thermalModel.m.
WYE_WINDING_WEIGHTS = {"active": 1.0, "inactive": 2.0}


def load_compiled_mat(
    path: str,
    winding_weights: Optional[dict[str, float]] = None,
) -> Trial:
    """Load a compiled thermal-test .mat into a Trial.

    Combines the active/inactive winding-phase ROIs into a single effective
    winding temperature (weighted average) and maps the frame ROI to the
    housing temperature. Heat input q and ambient temperature are taken
    directly from the struct.

    Args:
        path: Path to a compiled .mat file.
        winding_weights: ROI weights for the effective winding temperature,
            e.g. {"active": 1.0, "inactive": 2.0}. Defaults to the Wye
            convention (active + 2*inactive)/3.

    Returns:
        A Trial with t, q, winding temp (Tw), housing temp (Th), and
        ambient temperature.
    """
    if winding_weights is None:
        winding_weights = WYE_WINDING_WEIGHTS

    # squeeze_me + struct_as_record=False -> access fields as attributes.
    mat = loadmat(path, squeeze_me=True, struct_as_record=False)
    d = mat["data"]

    # Weighted average of the winding-phase ROIs -> effective winding temp.
    total = sum(winding_weights.values())
    Tw = np.zeros_like(np.asarray(d.t, dtype=float))
    for roi, weight in winding_weights.items():
        Tw += weight * np.asarray(getattr(d, roi), dtype=float)
    Tw /= total

    return Trial(
        t=np.asarray(d.t, dtype=float),
        q=np.asarray(d.q, dtype=float),
        Tw=Tw,
        Th=np.asarray(d.frame, dtype=float),  # frame ROI is the housing
        T_ambient=float(d.ambient),
    )
