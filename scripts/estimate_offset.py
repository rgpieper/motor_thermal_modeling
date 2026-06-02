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

from motor_thermal_modeling.data.assemble import assemble_trial  # noqa: E402
from motor_thermal_modeling.data.daq import (  # noqa: E402
    DAQStream,
    load_daq_csv,
)
from motor_thermal_modeling.data.thermal_camera import (  # noqa: E402
    TemperatureStream,
    load_analyzir_csv,
)
from motor_thermal_modeling.dataset import Trial  # noqa: E402
from motor_thermal_modeling.identification import (  # noqa: E402
    identify_regression,
)
from motor_thermal_modeling.models import simulate_linear  # noqa: E402


def _early_winding_rmse(params, trial: Trial, window_s: float) -> float:
    """Winding-trajectory RMSE over the early window after heating onset.

    Alignment information lives in the early winding transient. The full
    trajectory is dominated by slow dynamics and is nearly insensitive to
    the offset, so restricting to an early window makes Delta identifiable.
    """
    n = max(2, int(window_s / (trial.t[1] - trial.t[0])))
    TW, _ = simulate_linear(
        params, trial.t, trial.q, trial.T_ambient,
        Tw0=trial.Tw[0], Th0=trial.Th[0],
    )
    return float(np.sqrt(np.mean((TW[:n] - trial.Tw[:n]) ** 2)))


def estimate_offset(
    temp: TemperatureStream,
    daq: DAQStream,
    current,
    dt: float = 0.5,
    window_s: float = 300.0,
    max_lag: float = 90.0,
    post_margin: float = 10.0,
    min_baseline_s: float = 2.0,
    coarse: float = 1.0,
    fine: float = 0.1,
    rise_C: float = 0.3,
) -> float:
    """Estimate the daq->temp clock offset that best explains the data.

    Coarse-then-fine 1-D search using the (fast) regression fit's trajectory
    RMSE as the objective. The search is restricted to physically valid
    offsets: the heating onset must fall after the temperature recording
    began (so there is real pre-heating baseline, not interpolation
    clamping) and no later than the visible winding rise. Without these
    bounds the search can find a spurious minimum where clamped, artificially
    flat early data fakes a low RMSE.

    Args:
        temp: Temperature stream.
        daq: DAQ voltage stream.
        current: Prescribed current [A] (scalar or per-sample array).
        dt: Common-grid sample period used during the search [s].
        window_s: Length of the early window the objective is evaluated over
            [s] -- where the offset is identifiable.
        max_lag: Largest plausible lag of the visible winding rise behind the
            true heating onset [s] -- lower bound on the search.
        post_margin: Allow the onset slightly past the detected rise, in case
            onset detection fired early [s].
        min_baseline_s: Require at least this much pre-heating baseline [s].
        coarse: Coarse search step [s].
        fine: Fine search step [s].
        rise_C: Winding rise above baseline used to seed the onset [C].

    Returns:
        The estimated offset Delta [s] (temp_time = daq_time + Delta).
    """
    # Independent onset detection: winding rise (temp clock) vs voltage step
    # (daq clock). The voltage step is sharp/precise; the winding rise lags.
    base = temp.winding[:200].mean()
    t0_T = temp.t[int(np.argmax(temp.winding > base + rise_C))]
    vth = 0.05 * np.abs(daq.voltage).max()
    t0_V = daq.t[int(np.argmax(np.abs(daq.voltage) > vth))]
    seed = t0_T - t0_V  # offset if the rise == onset (an upper bound, ~)

    # Physically valid offset window:
    #   heating onset (t_start = t0_V + offset) must satisfy
    #   temp.t[0] + min_baseline <= t_start <= t0_T + post_margin
    lo = max(seed - max_lag, temp.t[0] + min_baseline_s - t0_V)
    hi = seed + post_margin

    def cost(offset: float) -> float:
        trial = assemble_trial(temp, daq, current, offset=offset, grid_dt=dt)
        return _early_winding_rmse(identify_regression(trial), trial, window_s)

    # Coarse search across the valid window, then refine near the best.
    coarse_grid = np.arange(lo, hi + 1e-9, coarse)
    best = coarse_grid[int(np.argmin([cost(o) for o in coarse_grid]))]
    fine_grid = best + np.arange(-coarse, coarse + 1e-9, fine)
    best = float(np.clip(fine_grid[int(np.argmin([cost(o) for o in fine_grid]))], lo, hi))
    return best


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
    offset = estimate_offset(temp, daq, current, dt=dt)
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
