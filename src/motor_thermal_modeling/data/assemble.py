"""Assemble a temperature stream and a DAQ stream into a fittable Trial.

This is the going-forward path: given two streams that carry their own real
timestamps (plus a known/explicit clock offset between them), compute the
heat input q = V*I and interpolate both onto a common uniform grid. The only
adjustment between the two clocks is a rigid time shift (`offset`) -- the
time axes are never scaled/warped.

When the two devices share a clock (e.g. both carry absolute timestamps),
`offset` is 0 or the known difference. For legacy data whose relative
clocks are unknown, estimate `offset` first (see scripts/estimate_offset.py)
and pass it in.
"""

from __future__ import annotations

from typing import Optional, Union

import numpy as np
import numpy.typing as npt

from ..dataset import Trial
from .daq import DAQStream
from .thermal_camera import TemperatureStream

# Current may be a constant scalar (assumed-constant supply) or a measured
# per-sample timeseries aligned to the DAQ stream.
Current = Union[float, npt.ArrayLike]


def heating_onset_index(
    voltage: npt.ArrayLike,
    t: npt.ArrayLike,
    voltage_onset_frac: float = 0.05,
    min_on_s: float = 0.5,
) -> int:
    """Index where the voltage sustains a rise (debounced against glitches).

    Returns the first sample that begins a run of at least `min_on_s` above
    the threshold, so a brief turn-on spike or noise glitch is ignored and
    the real power-on is found.

    Args:
        voltage: Voltage samples.
        t: Matching time vector [s] (used to size the debounce window).
        voltage_onset_frac: Threshold as a fraction of peak |voltage|.
        min_on_s: Minimum sustained-above duration to count as on [s].

    Returns:
        Index of the heating onset.
    """
    v = np.abs(np.asarray(voltage, dtype=float))
    above = v > voltage_onset_frac * v.max()
    dt = float(np.median(np.diff(np.asarray(t, dtype=float))))
    n = max(1, int(round(min_on_s / dt)))
    if n == 1:
        return int(np.argmax(above))
    # Run length of consecutive "above" samples ending at each position.
    run = np.convolve(above.astype(int), np.ones(n, dtype=int), mode="valid")
    hits = np.where(run == n)[0]
    return int(hits[0]) if hits.size else int(np.argmax(above))


def rise_onset_index(
    signal: npt.ArrayLike,
    t: npt.ArrayLike,
    baseline_s: float = 10.0,
    k_std: float = 4.0,
    min_rise: float = 0.2,
    min_on_s: float = 1.0,
) -> int:
    """Index where a temperature signal sustains a rise above baseline noise.

    Establishes a baseline mean/std from the first `baseline_s` of the
    signal, then returns the first sample beginning a run of at least
    `min_on_s` that exceeds the baseline by max(k_std*std, min_rise). Used to
    find the foot of the winding rise for onset-to-onset clock alignment.
    Assumes the recording starts before the rise (a real pre-rise baseline
    exists).

    Args:
        signal: Temperature samples.
        t: Matching time vector [s].
        baseline_s: Pre-rise window used to set the baseline [s].
        k_std: Rise threshold in baseline-noise standard deviations.
        min_rise: Absolute floor on the threshold above baseline [C].
        min_on_s: Minimum sustained-above duration (debounce) [s].

    Returns:
        Index of the rise foot.
    """
    sig = np.asarray(signal, dtype=float)
    dt = float(np.median(np.diff(np.asarray(t, dtype=float))))
    n_base = max(5, int(baseline_s / dt))
    base = sig[:n_base].mean()
    std = sig[:n_base].std()
    above = sig > base + max(k_std * std, min_rise)
    n = max(1, int(round(min_on_s / dt)))
    if n == 1:
        return int(np.argmax(above))
    run = np.convolve(above.astype(int), np.ones(n, dtype=int), mode="valid")
    hits = np.where(run == n)[0]
    return int(hits[0]) if hits.size else int(np.argmax(above))


def assemble_trial(
    temp: TemperatureStream,
    daq: DAQStream,
    current: Current,
    offset: float = 0.0,
    grid_dt: Optional[float] = None,
    voltage_onset_frac: float = 0.05,
) -> Trial:
    """Combine temperature and DAQ streams into a Trial.

    The trial begins at the heating onset (detected from the voltage step)
    and runs to the end of the temperature recording, so it captures both
    heating and any cooling tail. Ambient is the average temperature before
    heating onset.

    Args:
        temp: Temperature stream (winding + frame), with its own time base.
        daq: DAQ voltage stream, with its own time base.
        current: Prescribed current [A] -- a scalar (constant) or a
            per-sample array aligned to `daq`. Heat input is q = V * I.
        offset: Clock offset mapping the DAQ time base onto the temperature
            time base (temp_time = daq_time + offset). 0 when clocks are
            shared; otherwise the estimated/known Delta.
        grid_dt: Common-grid sample period [s]. Defaults to the temperature
            stream's median sample period.
        voltage_onset_frac: Fraction of peak |voltage| used as the threshold
            for detecting heating onset.

    Returns:
        A Trial (t starting at 0 = heating onset), with q, winding temp
        (Tw), housing temp (Th), and ambient.
    """
    # Heat input on the DAQ clock: q = V * I.
    q_daq = daq.voltage * np.asarray(current, dtype=float)

    # Heating onset on the DAQ clock (sustained voltage step, glitch-robust),
    # mapped to the temperature clock via the offset.
    i_on = heating_onset_index(daq.voltage, daq.t, voltage_onset_frac)
    t_start = daq.t[i_on] + offset

    # Common uniform grid from heating onset to end of the temperature record.
    dt = grid_dt if grid_dt is not None else float(np.median(np.diff(temp.t)))
    grid = np.arange(0.0, temp.t[-1] - t_start, dt)
    times = t_start + grid  # corresponding instants in the temperature clock

    # Interpolate each stream onto the grid using its own real timestamps
    # (rigid shift only -- no time warping).
    Tw = np.interp(times, temp.t, temp.winding)
    Th = np.interp(times, temp.t, temp.frame)
    q = np.interp(times, daq.t + offset, q_daq, left=0.0, right=0.0)
    q = np.clip(q, 0.0, None)  # drop tiny negative baseline noise

    # Ambient = average temperature (both ROIs) before heating onset.
    pre = temp.t < t_start
    if pre.any():
        ambient = float(
            np.concatenate([temp.winding[pre], temp.frame[pre]]).mean()
        )
    else:
        ambient = float((Tw[0] + Th[0]) / 2.0)

    return Trial(t=grid, q=q, Tw=Tw, Th=Th, T_ambient=ambient)
