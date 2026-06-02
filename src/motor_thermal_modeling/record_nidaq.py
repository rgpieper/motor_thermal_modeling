"""Live voltage acquisition from a USB NI-DAQ card for thermal tests.

Continuously logs voltage from one analog-input channel and writes a CSV
with columns `Time` (seconds from start) and `Voltage` -- the same format
the rest of the pipeline expects and that `tools/daq_mat_to_csv.m` produces
from old MATLAB DAQ files. Port/replacement of thermalTestDAQ.m.

Run it, let it collect for the duration of the test, then press Ctrl+C to
stop and save. The file is also checkpointed to disk periodically so a
crash or accidental kill doesn't lose the whole collection.

Usage:
    uv run python -m motor_thermal_modeling.record_nidaq            # default name
    uv run python -m motor_thermal_modeling.record_nidaq my_test    # custom name
"""

import sys
import time
from datetime import datetime

import matplotlib.pyplot as plt
import nidaqmx
import pandas as pd
from nidaqmx.constants import (
    READ_ALL_AVAILABLE,
    AcquisitionType,
    TerminalConfiguration,
)
from nidaqmx.system import System

# ---- configuration --------------------------------------------------------
SAMPLE_RATE = 30.0          # [Hz] acquisition rate (Flir camera runs ~8.7 Hz)
CHANNEL = "ai0"             # analog-input channel (set hardware switch to FS)
V_MIN, V_MAX = -5.0, 5.0    # [V] input range
DEVICE = None               # None -> auto-detect the single connected device
LIVE_PLOT = True            # show a live voltage plot while collecting
PLOT_WINDOW_S = 30.0        # rolling plot window [s]; None -> show everything
POLL_INTERVAL_S = 0.2       # how often to drain the DAQ buffer [s]
CHECKPOINT_S = 30.0         # how often to flush data to disk [s]; None -> off
# ---------------------------------------------------------------------------


def detect_device() -> str:
    """Return the name of the single connected NI device.

    Mirrors thermalTestDAQ.m, which asserts exactly one device is present.

    Returns:
        The NI device name (e.g. "Dev1").

    Raises:
        RuntimeError: If zero or more than one device is connected.
    """
    names = [dev.name for dev in System.local().devices]
    if len(names) != 1:
        raise RuntimeError(
            f"Expected exactly one NI device, found {names}. "
            f"Set DEVICE explicitly to choose one."
        )
    return names[0]


def save_csv(
    times: list[float],
    volts: list[float],
    path: str,
    start_dt: "datetime | None" = None,
) -> None:
    """Write the collected samples to a CSV.

    Columns are `Time` (seconds from start) and `Voltage` [V]. If `start_dt`
    is given, an absolute `Datetime` column is added (start_dt + Time), so
    this stream shares a wall-clock with the thermal-camera timestamps and
    can be aligned without a clock-offset search.
    """
    df = pd.DataFrame({"Time": times, "Voltage": volts})
    if start_dt is not None:
        df["Datetime"] = pd.to_datetime(start_dt) + pd.to_timedelta(
            df["Time"], unit="s"
        )
    df.to_csv(path, index=False)


def main(filename: str = "DEMO_REC.csv") -> None:
    """Run a continuous voltage acquisition until interrupted, then save.

    Args:
        filename: Output CSV path. A .csv extension is added if missing.
    """
    if not filename.endswith(".csv"):
        filename += ".csv"

    device = DEVICE or detect_device()
    dt = 1.0 / SAMPLE_RATE
    times: list[float] = []
    volts: list[float] = []

    print(f"Setting up DAQ on {device}/{CHANNEL} at {SAMPLE_RATE} Hz...")
    with nidaqmx.Task() as task:
        # Differential mode: the source is floating (no shared ground).
        task.ai_channels.add_ai_voltage_chan(
            f"{device}/{CHANNEL}",
            min_val=V_MIN,
            max_val=V_MAX,
            terminal_config=TerminalConfiguration.DIFF,
        )
        # Hardware-timed continuous sampling at the configured rate.
        task.timing.cfg_samp_clk_timing(
            rate=SAMPLE_RATE,
            sample_mode=AcquisitionType.CONTINUOUS,
        )

        # Optional live plot.
        fig = line = None
        if LIVE_PLOT:
            plt.ion()
            fig, ax = plt.subplots()
            (line,) = ax.plot([], [])
            ax.set_xlabel("Time (sec)")
            ax.set_ylabel("Voltage (V)")

        print("Collecting. Press Ctrl+C to stop and save.")
        task.start()
        # Wall-clock at acquisition start; stamped onto every sample so this
        # stream can be aligned to the thermal-camera clock by absolute time.
        start_dt = datetime.now()
        last_checkpoint = time.monotonic()

        try:
            while True:
                # Drain whatever samples are in the buffer (may be empty).
                new = task.read(number_of_samples_per_channel=READ_ALL_AVAILABLE)
                if new:
                    # Hardware-timed, so timestamps are sample index * dt.
                    start = len(volts)
                    times.extend((start + i) * dt for i in range(len(new)))
                    volts.extend(new)

                    if LIVE_PLOT:
                        _update_plot(fig, line, times, volts)

                # Periodically flush to disk so a crash can't lose it all.
                now = time.monotonic()
                if CHECKPOINT_S and now - last_checkpoint >= CHECKPOINT_S:
                    save_csv(times, volts, filename, start_dt)
                    last_checkpoint = now

                # Sleep so we poll, rather than busy-wait pinning the CPU.
                time.sleep(POLL_INTERVAL_S)

        except KeyboardInterrupt:
            print("\nStopping DAQ...")
        finally:
            # Always grab any final buffered samples and save, even on error.
            try:
                tail = task.read(
                    number_of_samples_per_channel=READ_ALL_AVAILABLE
                )
                start = len(volts)
                times.extend((start + i) * dt for i in range(len(tail)))
                volts.extend(tail)
            except Exception:
                pass  # task may already be stopped; save what we have
            save_csv(times, volts, filename, start_dt)
            print(f"Saved {len(volts)} samples to {filename}")


def _update_plot(fig, line, times: list[float], volts: list[float]) -> None:
    """Redraw the live plot, showing only the last PLOT_WINDOW_S seconds."""
    if PLOT_WINDOW_S is not None and times:
        t_min = times[-1] - PLOT_WINDOW_S
        # Find the first index within the window (times is increasing).
        start = next((i for i, t in enumerate(times) if t >= t_min), 0)
    else:
        start = 0
    line.set_data(times[start:], volts[start:])
    line.axes.relim()
    line.axes.autoscale_view()
    fig.canvas.draw()
    fig.canvas.flush_events()


if __name__ == "__main__":
    # Optional collection name as the first CLI argument.
    name = sys.argv[1] if len(sys.argv) > 1 else "DEMO_REC.csv"
    main(name)
