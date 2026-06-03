"""Standalone helper: build a Trial from a legacy "compiled" .mat file.

This is a best-effort converter, not part of the supported library API --
historical compiled .mat files won't all share exactly this layout, and how
a Trial is ultimately stored/consumed (in memory vs on disk) is still open.
Keep this conversion at arm's length from src/ so the library only depends
on the going-forward data formats.

The compiled .mat (from MATLAB compileData_thermalTest.m) is a struct with
all signals already synchronized and interpolated to a common grid:
    fields: t, active, inactive, frame, voltage, resistance, q  (arrays)
            ambient                                              (scalar)

Usage:
    uv run python scripts/compiled_mat_to_trial.py data/split_8A_compiled_NEW_20240311.mat
    uv run python scripts/compiled_mat_to_trial.py <file.mat> --fit
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.io import loadmat

# Run without depending on the editable install (which cloud sync can break
# -- see .plans/cloud-sync-venv-pth-issue.md): import straight from src/.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from motor_thermal_modeling.dataset import Trial  # noqa: E402

# Delta convention: effective winding temp = (active + 2*inactive)/3
# (1 hot direct phase + 2 cooler series phases). Wye motors would use
# (2*active + inactive)/3.
DELTA_WINDING_WEIGHTS = {"active": 1.0, "inactive": 2.0}


def compiled_mat_to_trial(
    path: str,
    winding_weights: Optional[dict[str, float]] = None,
) -> Trial:
    """Convert a compiled thermal-test .mat into a Trial.

    Combines the active/inactive winding-phase ROIs into one effective
    winding temperature (weighted average) and maps the frame ROI to the
    housing temperature. Heat input q and ambient come straight from the
    struct.

    Args:
        path: Path to a compiled .mat file.
        winding_weights: ROI weights for the effective winding temperature.
            Defaults to the Delta convention (active + 2*inactive)/3.

    Returns:
        A Trial with t, q, winding temp (Tw), housing temp (Th), ambient.
    """
    if winding_weights is None:
        winding_weights = DELTA_WINDING_WEIGHTS

    # squeeze_me + struct_as_record=False -> access fields as attributes.
    d = loadmat(path, squeeze_me=True, struct_as_record=False)["data"]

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


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mat_path", help="Path to a compiled .mat file")
    parser.add_argument(
        "-o",
        "--save",
        metavar="OUT.npz",
        help="Save the resulting Trial to a .npz file for later loading",
    )
    parser.add_argument(
        "--fit",
        action="store_true",
        help="Also fit the linear model and report winding/housing RMSE",
    )
    args = parser.parse_args()

    trial = compiled_mat_to_trial(args.mat_path)
    if args.save:
        trial.save(args.save)
        print(f"Saved Trial to {args.save}")
    print(
        f"Trial: {len(trial.t)} samples, "
        f"t=[{trial.t[0]:.1f},{trial.t[-1]:.1f}]s, "
        f"ambient={trial.T_ambient:.2f}C\n"
        f"  Tw=[{trial.Tw.min():.1f},{trial.Tw.max():.1f}]C  "
        f"Th=[{trial.Th.min():.1f},{trial.Th.max():.1f}]C  "
        f"q=[{trial.q.min():.2f},{trial.q.max():.2f}]W"
    )

    if args.fit:
        # Imported here so the basic conversion path stays import-light.
        from motor_thermal_modeling.identification import fit
        from motor_thermal_modeling.models import simulate_linear

        params = fit(trial, weight_W=0.8)
        TW, TH = simulate_linear(
            params, trial.t, trial.q, trial.T_ambient,
            Tw0=trial.Tw[0], Th0=trial.Th[0],
        )
        rmse_w = np.sqrt(np.mean((TW - trial.Tw) ** 2))
        rmse_h = np.sqrt(np.mean((TH - trial.Th) ** 2))
        print(
            f"  fit: Rwa={params.Rwa:.3g} Rha={params.Rha:.3g} "
            f"Rwh={params.Rwh:.3g} Cw={params.Cw:.3g} Ch={params.Ch:.3g}\n"
            f"  winding RMSE={rmse_w:.3f}C  housing RMSE={rmse_h:.3f}C"
        )


if __name__ == "__main__":
    _main()
