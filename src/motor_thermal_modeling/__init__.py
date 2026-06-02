"""Motor thermal modeling: simulate and fit lumped-parameter thermal models."""

from .data import load_compiled_mat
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
    "load_compiled_mat",
]
