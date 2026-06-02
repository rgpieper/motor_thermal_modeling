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
from .models import simulate_linear
from .params import MotorConstants, ThermalParams

__all__ = [
    "ThermalParams",
    "MotorConstants",
    "Trial",
    "simulate_linear",
    "identify_regression",
    "refine_output_error",
    "fit",
    "TemperatureStream",
    "DAQStream",
    "load_analyzir_csv",
    "load_daq_csv",
    "assemble_trial",
]
