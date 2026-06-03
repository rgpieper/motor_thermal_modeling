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
    uv run python scripts/estimate_offset.py TEMP.csv DAQ.csv CURRENT \
        [-o OUT.npz] [--plot [OUT.png]]
    e.g. ... data/split_8A_20240311.csv data/split_8A_20240311_daq.csv 8 --plot

`--plot` (bare) shows the alignment-verification panels; `--plot out.png`
saves them. Use it to confirm the winding starts rising at the onset line
and the voltage drop coincides with the temperature peak.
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


def _power_off_index(daq: DAQStream) -> int:
    """Index of power-off (end of the sustained voltage-on run).

    Runs the debounced onset detector on the time-reversed voltage, so the
    "onset" it finds from the end is the on->off transition.
    """
    n = len(daq.t)
    dt = float(np.median(np.diff(daq.t)))
    rev = heating_onset_index(daq.voltage[::-1], np.arange(n) * dt)
    return n - 1 - rev


def plot_alignment(
    temp: TemperatureStream,
    daq: DAQStream,
    offset: float,
    zoom_s: float = 30.0,
):
    """Zoomed voltage-vs-temperature panels for verifying clock alignment.

    Two side-by-side panels (twin y-axes, shared time origin at the heating
    onset): one zoomed to the onset (t=0), one to the power-off (voltage
    drop). Voltage is on the left axis, measured winding/housing temperature
    on the right; the dotted line marks each event. With a correct offset the
    winding should begin rising right at the onset line, and the voltage drop
    should coincide with the temperature peak.

    Args:
        temp: Temperature stream.
        daq: DAQ voltage stream.
        offset: Clock offset Delta [s] (temp_time = daq_time + offset).
        zoom_s: Half-width of each zoom window [s].

    Returns:
        The matplotlib Figure.
    """
    import matplotlib.pyplot as plt

    i_on = heating_onset_index(daq.voltage, daq.t)
    t_start = daq.t[i_on] + offset
    daq_t_s = daq.t - daq.t[i_on]            # voltage onset -> 0
    temp_t_s = temp.t - t_start              # temp in trial clock
    t_off_s = daq.t[_power_off_index(daq)] - daq.t[i_on]

    fig, (ax_on, ax_off) = plt.subplots(1, 2, figsize=(11, 4))
    for ax, center, title in [(ax_on, 0.0, "alignment @ onset"),
                              (ax_off, t_off_s, "alignment @ power-off")]:
        ax.plot(daq_t_s, daq.voltage, color="tab:green", lw=0.9,
                label="voltage")
        ax.axvline(center, color="k", ls=":", lw=1.0)
        ax.set_xlabel("Time from onset (s)")
        ax.set_ylabel("Voltage (V)", color="tab:green")
        ax.tick_params(axis="y", labelcolor="tab:green")
        ax.set_xlim(center - zoom_s, center + zoom_s)
        ax.set_title(title)

        axt = ax.twinx()
        axt.plot(temp_t_s, temp.winding, color="#0072BD", lw=0.9,
                 label="winding")
        axt.plot(temp_t_s, temp.frame, color="#4DBEEE", lw=0.9,
                 label="housing")
        axt.set_ylabel("Temperature (C)", color="#0072BD")
        axt.tick_params(axis="y", labelcolor="#0072BD")
        if ax is ax_on:
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = axt.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8)

    fig.suptitle(f"clock offset = {offset:.2f} s")
    fig.tight_layout()
    return fig


def _main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("temp_csv", help="AnalyzIR temperature CSV")
    ap.add_argument("daq_csv", help="DAQ voltage CSV")
    ap.add_argument("current", type=float, help="prescribed current [A]")
    ap.add_argument("--unit", default="C", help="temp unit: C or F")
    ap.add_argument("--dt", type=float, default=0.5, help="grid period [s]")
    ap.add_argument("-o", "--save", help="save the Trial to a .npz file")
    ap.add_argument(
        "--plot",
        nargs="?",
        const="",
        default=None,
        metavar="OUT.png",
        help="plot alignment panels; give a path to save, or bare to show",
    )
    args = ap.parse_args()

    temp = load_analyzir_csv(args.temp_csv, unit=args.unit)
    daq = load_daq_csv(args.daq_csv)
    offset = estimate_offset(temp, daq)
    trial = assemble_trial(temp, daq, args.current, offset=offset, grid_dt=args.dt)

    print(f"estimated offset Delta = {offset:.2f} s")
    print(
        f"Trial: {len(trial.t)} samples, dur={trial.t[-1]:.1f}s, "
        f"ambient={trial.T_ambient:.2f}C"
    )
    if args.save:
        trial.save(args.save)
        print(f"saved Trial to {args.save}")

    if args.plot is not None:
        fig = plot_alignment(temp, daq, offset)
        if args.plot:  # a path was given -> save
            fig.savefig(args.plot, dpi=120)
            print(f"saved alignment plot to {args.plot}")
        else:  # bare --plot -> show interactively
            import matplotlib.pyplot as plt
            plt.show()


if __name__ == "__main__":
    _main()
