"""Motor thermal modeling: simulate and fit lumped-parameter thermal models."""

from .data import (
    DAQStream,
    TemperatureStream,
    assemble_trial,
    load_analyzir_csv,
    load_daq_csv,
)
from .dataset import Trial
from .identification import fit, identify_regression, refine_output_error
from .limits import (
    capability_curve,
    capability_curve_by_time,
    continuous_current,
    peak_current,
    plot_capability_curve,
    runaway_current,
    time_to_failure,
)
from .models import simulate_linear, simulate_nonlinear
from .params import MotorConstants, ThermalParams

__all__ = [
    "ThermalParams",
    "MotorConstants",
    "Trial",
    "simulate_linear",
    "simulate_nonlinear",
    "identify_regression",
    "refine_output_error",
    "fit",
    "continuous_current",
    "runaway_current",
    "time_to_failure",
    "capability_curve",
    "capability_curve_by_time",
    "peak_current",
    "plot_capability_curve",
    "TemperatureStream",
    "DAQStream",
    "load_analyzir_csv",
    "load_daq_csv",
    "assemble_trial",
]
