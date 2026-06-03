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
from motor_thermal_modeling.identification import (  # noqa: E402
    identify_regression,
)
from motor_thermal_modeling.models import simulate_linear  # noqa: E402


def estimate_offset(
    temp: TemperatureStream,
    daq: DAQStream,
    current,
    dt: float = 0.5,
    window_s: float = 300.0,
    max_lag: float = 90.0,
    post_margin: float = 10.0,
    coarse: float = 1.0,
    fine: float = 0.1,
    rise_C: float = 0.3,
) -> float:
    """Estimate the daq->temp clock offset that best explains the data.

    The offset is the only thing that aligns the heat input to the measured
    temperature, so the search holds the temperature window FIXED (a common
    grid over the whole recording, independent of the offset) and slides only
    q. The objective is the winding RMSE over an early window spanning the
    rise -- where alignment is identifiable (the full trajectory is dominated
    by slow dynamics and is nearly insensitive to the offset).

    Holding the window fixed is what makes the estimate well-posed: if instead
    each candidate trial were trimmed to its own heating onset, the objective
    would be confounded with where the window starts, and the result would
    depend on the onset definition rather than on the physical alignment.

    Args:
        temp: Temperature stream.
        daq: DAQ voltage stream.
        current: Prescribed current [A] (scalar or per-sample array).
        dt: Common-grid sample period used during the search [s].
        window_s: Length of the early (post-rise) window scored [s].
        max_lag: Largest plausible lag of the visible winding rise behind the
            true heating onset [s] -- lower bound on the search.
        post_margin: Allow q's turn-on slightly past the visible rise [s].
        coarse: Coarse search step [s].
        fine: Fine search step [s].
        rise_C: Winding rise above baseline marking the rise onset [C].

    Returns:
        The estimated offset Delta [s] (temp_time = daq_time + Delta).
    """
    # Onset references: winding rise (temp clock) and the sustained voltage
    # step (daq clock, glitch-robust).
    base = temp.winding[:200].mean()
    t0_T = temp.t[int(np.argmax(temp.winding > base + rise_C))]
    t0_V = daq.t[heating_onset_index(daq.voltage, daq.t)]
    seed = t0_T - t0_V  # offset that puts q's turn-on at the visible rise

    q_daq = daq.voltage * np.asarray(current, dtype=float)

    # Fixed temperature grid/window over the whole recording (offset-free).
    T0 = temp.t[0]
    grid = np.arange(0.0, temp.t[-1] - T0, dt)
    times = T0 + grid
    Tw = np.interp(times, temp.t, temp.winding)
    Th = np.interp(times, temp.t, temp.frame)
    pre = times < t0_T
    ambient = float(np.concatenate([Tw[pre], Th[pre]]).mean())

    # Score window: spans the winding rise (a bit before to window_s after).
    rise_i = int((t0_T - T0) / dt)
    w0 = max(0, rise_i - int(30.0 / dt))
    w1 = rise_i + int(window_s / dt)

    def cost(offset: float) -> float:
        # Only q moves with the offset; the temperature window is fixed.
        q = np.clip(
            np.interp(times, daq.t + offset, q_daq, left=0.0, right=0.0),
            0.0, None,
        )
        trial = Trial(t=grid, q=q, Tw=Tw, Th=Th, T_ambient=ambient)
        p = identify_regression(trial)
        if min(p.Rwa, p.Rha, p.Rwh, p.Cw, p.Ch) <= 0.0:
            return 1e6  # non-physical fit -> reject this offset
        TW, _ = simulate_linear(p, grid, q, ambient, Tw0=Tw[0], Th0=Th[0])
        r = float(np.sqrt(np.mean((TW[w0:w1] - Tw[w0:w1]) ** 2)))
        return r if np.isfinite(r) else 1e6

    # Coarse-then-fine search over a physically bounded offset range.
    lo, hi = seed - max_lag, seed + post_margin
    coarse_grid = np.arange(lo, hi + 1e-9, coarse)
    best = coarse_grid[int(np.argmin([cost(o) for o in coarse_grid]))]
    fine_grid = best + np.arange(-coarse, coarse + 1e-9, fine)
    best = float(fine_grid[int(np.argmin([cost(o) for o in fine_grid]))])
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
