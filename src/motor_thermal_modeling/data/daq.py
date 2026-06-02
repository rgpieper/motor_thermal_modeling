"""Load DAQ voltage CSVs (from record_nidaq.py or tools/daq_mat_to_csv.m).

Expected columns: `Time` (seconds from start of acquisition) and `Voltage`
[V]. An optional `Datetime` column (absolute wall-clock time per sample,
written by record_nidaq.py) may also be present and is ignored here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy.typing as npt
import pandas as pd


@dataclass(frozen=True)
class DAQStream:
    """Voltage timeseries from the DAQ.

    Attributes:
        t: (n,) seconds from the start of acquisition.
        voltage: (n,) measured voltage [V].
    """

    t: npt.NDArray
    voltage: npt.NDArray


def load_daq_csv(path: str) -> DAQStream:
    """Load a DAQ CSV into a DAQStream.

    Args:
        path: Path to a CSV with `Time` and `Voltage` columns.

    Returns:
        A DAQStream with time (seconds from start) and voltage.
    """
    df = pd.read_csv(path)
    return DAQStream(
        t=df["Time"].to_numpy(dtype=float),
        voltage=df["Voltage"].to_numpy(dtype=float),
    )
