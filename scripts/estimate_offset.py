"""Estimate the temperature<->DAQ clock offset for legacy data.

Older tests recorded the thermal camera and the DAQ on independent clocks
with no shared time reference, so the relative offset (Delta) between them
is unknown. Onset detection alone can't localize it well enough -- a few
seconds of error distorts the fast winding parameters. Instead, estimate
Delta from the data itself: the voltage step pins the heating onset on the
DAQ side precisely, and the offset that best explains the (fast-rising)
winding temperature is found by a 1-D search over fit quality.

This legacy alignment lives in a script, outside the core library: once new
collections carry shared timestamps, the library's assemble_trial can be
called with a known offset and no search is needed.

Usage:
    uv run python scripts/estimate_offset.py TEMP.csv DAQ.csv CURRENT [-o OUT.npz]
    e.g. ... data/split_8A_20240311.csv data/split_8A_20240311_daq.csv 8
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

# Run without depending on the editable install (cloud sync can break it).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from motor_thermal_modeling.data.assemble import (  # noqa: E402
    assemble_trial,
    heating_onset_index,
    rise_onset_index,
)
from motor_thermal_modeling.data.daq import (  # noqa: E402
    DAQStream,
    load_daq_csv,
)
from motor_thermal_modeling.data.thermal_camera import (  # noqa: E402
    TemperatureStream,
    load_analyzir_csv,
)
from motor_thermal_modeling.dataset import Trial  # noqa: E402


def estimate_offset(
    temp: TemperatureStream,
    daq: DAQStream,
    baseline_s: float = 10.0,
    k_std: float = 4.0,
    min_on_s: float = 1.0,
) -> float:
    """Estimate the daq->temp clock offset by onset-to-onset alignment.

    Anchors the heating onset independently on each clock and takes their
    difference: the sharp, debounced voltage step on the DAQ clock, and the
    foot of the winding-temperature rise (first sustained excursion above
    baseline noise) on the temperature clock.

    This deliberately does NOT use the fitting RMSE to align. The RMSE is
    nearly flat over several seconds of misalignment -- the model absorbs the
    error into Cw -- so an RMSE search cannot pin the offset and drifts q a
    few seconds ahead of the actual winding rise. Anchoring on the physical
    onsets puts q's turn-on right at the winding rise, and empirically gives
    equal-or-better RMSE with a more trustworthy Cw.

    Args:
        temp: Temperature stream.
        daq: DAQ voltage stream.
        baseline_s: Pre-rise window used to set the winding baseline [s].
        k_std: Winding-rise threshold in baseline-noise std devs.
        min_on_s: Sustained-rise duration required (debounce) [s].

    Returns:
        The estimated offset Delta [s] (temp_time = daq_time + Delta).
    """
    i_v = heating_onset_index(daq.voltage, daq.t)
    i_w = rise_onset_index(
        temp.winding, temp.t,
        baseline_s=baseline_s, k_std=k_std, min_on_s=min_on_s,
    )
    return float(temp.t[i_w] - daq.t[i_v])


def build_trial(
    temp_csv: str,
    daq_csv: str,
    current,
    unit: str = "C",
    dt: float = 0.5,
) -> tuple[Trial, float]:
    """Load legacy CSVs, estimate the offset, and assemble a Trial.

    Args:
        temp_csv: Path to the AnalyzIR temperature CSV.
        daq_csv: Path to the DAQ voltage CSV.
        current: Prescribed current [A].
        unit: Temperature unit of the AnalyzIR file ("C" or "F").
        dt: Common-grid sample period [s].

    Returns:
        (trial, offset) -- the assembled Trial and the estimated offset.
    """
    temp = load_analyzir_csv(temp_csv, unit=unit)
    daq = load_daq_csv(daq_csv)
    offset = estimate_offset(temp, daq)
    trial = assemble_trial(temp, daq, current, offset=offset, grid_dt=dt)
    return trial, offset


def _main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("temp_csv", help="AnalyzIR temperature CSV")
    ap.add_argument("daq_csv", help="DAQ voltage CSV")
    ap.add_argument("current", type=float, help="prescribed current [A]")
    ap.add_argument("--unit", default="C", help="temp unit: C or F")
    ap.add_argument("--dt", type=float, default=0.5, help="grid period [s]")
    ap.add_argument("-o", "--save", help="save the Trial to a .npz file")
    args = ap.parse_args()

    trial, offset = build_trial(
        args.temp_csv, args.daq_csv, args.current, args.unit, args.dt
    )
    print(f"estimated offset Delta = {offset:.2f} s")
    print(
        f"Trial: {len(trial.t)} samples, dur={trial.t[-1]:.1f}s, "
        f"ambient={trial.T_ambient:.2f}C"
    )
    if args.save:
        trial.save(args.save)
        print(f"saved Trial to {args.save}")


if __name__ == "__main__":
    _main()
