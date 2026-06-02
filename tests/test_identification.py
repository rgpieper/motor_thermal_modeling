"""Tests for parameter identification on synthetic data.

We generate data by simulating the model with known "true" parameters,
then check that identification recovers them. Synthetic data is the right
tool here: it's the only setting where we know the ground-truth answer, so
we can measure recovery error directly.
"""

import numpy as np

from motor_thermal_modeling.dataset import Trial
from motor_thermal_modeling.identification import (
    fit,
    identify_regression,
    refine_output_error,
)
from motor_thermal_modeling.models import simulate_linear
from motor_thermal_modeling.params import ThermalParams

TRUE = ThermalParams(Rwa=20.0, Rha=18.0, Rwh=0.15, Cw=12.0, Ch=140.0)
T_AMBIENT = 25.0


def _make_trial(q_level: float, rng=None, noise=0.0) -> Trial:
    """Simulate a heating test and return it as a Trial.

    A constant heat input from ambient excites the full heating transient,
    which is what makes the parameters identifiable. Optional Gaussian
    noise emulates thermal-camera measurement error.
    """
    # Fine grid (dt=0.1s) so the fast winding<->housing mode (~Rwh*Cw)
    # is well resolved -- mirrors the lab's finely interpolated real data
    # and keeps trapezoidal-integration bias negligible.
    t = np.linspace(0.0, 6000.0, 60001)
    q = np.full_like(t, q_level)
    Tw, Th = simulate_linear(TRUE, t, q, T_AMBIENT)
    if noise and rng is not None:
        Tw = Tw + rng.normal(0.0, noise, size=Tw.shape)
        Th = Th + rng.normal(0.0, noise, size=Th.shape)
    return Trial(t=t, q=q, Tw=Tw, Th=Th, T_ambient=T_AMBIENT)


def _max_rel_error(p: ThermalParams) -> float:
    """Largest relative error across the five parameters."""
    return max(
        abs(getattr(p, n) - getattr(TRUE, n)) / getattr(TRUE, n)
        for n in ("Rwa", "Rha", "Rwh", "Cw", "Ch")
    )


def test_regression_recovers_params_noise_free():
    """On clean data, the regression recovers the true params closely.

    With no measurement noise the only error is trapezoidal-integration
    discretization, so recovery should be tight. This validates both the
    regression assembly and the closed-form state-space recovery on a
    realistic transient.
    """
    trial = _make_trial(q_level=50.0)
    est = identify_regression(trial)
    assert _max_rel_error(est) < 0.01


def test_fit_recovers_params_with_noise():
    """The full fit recovers params from noisy data within tolerance.

    Adds realistic thermal-camera noise, then runs regression + refine.
    We allow looser tolerance than the clean case because noise biases the
    estimate, but recovery should still be solid.
    """
    rng = np.random.default_rng(0)
    trial = _make_trial(q_level=50.0, rng=rng, noise=0.5)
    est = fit(trial, weight_W=0.8)
    assert _max_rel_error(est) < 0.10


def test_refine_improves_trajectory_fit_under_noise():
    """Output-error refine fits the data at least as well as regression.

    The refine step explicitly minimizes simulated-trajectory error, so
    its trajectory RMSE against the noisy data should be no worse than the
    regression seed's. This is the concrete payoff of the second stage.
    """
    rng = np.random.default_rng(1)
    trial = _make_trial(q_level=50.0, rng=rng, noise=0.5)

    p_reg = identify_regression(trial)
    p_ref = refine_output_error(trial, p_reg, weight_W=0.8)

    def rmse(p):
        TW, TH = simulate_linear(
            p, trial.t, trial.q, trial.T_ambient,
            Tw0=trial.Tw[0], Th0=trial.Th[0],
        )
        return np.sqrt(np.mean((TW - trial.Tw) ** 2 + (TH - trial.Th) ** 2))

    assert rmse(p_ref) <= rmse(p_reg) + 1e-9


def test_multitrial_regression():
    """Two trials at different heat levels are fit jointly.

    Stacking trials into one regression should still recover the shared
    true parameters. This exercises the multi-trial path the lab uses when
    fitting across several characterization tests at once.
    """
    trials = [_make_trial(q_level=40.0), _make_trial(q_level=70.0)]
    est = identify_regression(trials)
    assert _max_rel_error(est) < 0.01
