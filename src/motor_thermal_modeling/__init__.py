"""Motor thermal modeling: simulate and fit lumped-parameter thermal models."""

from .models import simulate_linear
from .params import MotorConstants, ThermalParams

__all__ = ["ThermalParams", "MotorConstants", "simulate_linear"]
