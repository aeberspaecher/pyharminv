"""pyharminv: harmonic inversion of signals with robust Padé approximants.

Harmonic inversion decomposes a signal into damped complex exponentials
``c(t) = sum_k d_k exp(-i omega_k t)`` and thereby fits Lorentzian lines to
its spectrum. See :func:`harminv` for the main entry point.

For systems that are driven by unmeasured broadband noise rather than
decaying freely, :func:`ssi` (stochastic subspace identification, in the
covariance-driven and the data-driven variant) identifies the modes from
the response alone.
"""

from .classic import era, esprit
from .core import HarmInvResult, HarmInvWarning, harminv, harminv_window
from .fdm import fdm_window
from .frf import AAAResult, aaa, frf_modes, poles_on_line
from .multichannel import MultiHarmInvResult
from .pade import PadeResult, padeapprox, taylor_coeffs
from .preprocessing import FIRFilter, bandpass, detrend, highpass, lowpass, remove_mean
from .signals import lorentzian, random_vibration, synthetic_signal
from .subspace import (
                            SSIResult,
                            Stabilization,
                            mac,
                            output_correlation,
                            ssi,
                            ssi_cov,
                            ssi_data,
                            ssi_stabilization,
)
from .tracking import ModeTracks, track_modes

__version__ = "1.0.0"

__all__ = ["AAAResult", "FIRFilter", "HarmInvResult", "HarmInvWarning", "ModeTracks",
           "MultiHarmInvResult", "PadeResult", "SSIResult", "Stabilization", "aaa", "bandpass",
           "detrend", "era", "esprit", "fdm_window", "frf_modes", "harminv", "harminv_window",
           "highpass", "lorentzian", "lowpass", "mac", "output_correlation", "padeapprox",
           "poles_on_line", "random_vibration", "remove_mean", "ssi", "ssi_cov", "ssi_data",
           "ssi_stabilization", "synthetic_signal", "taylor_coeffs", "track_modes", "__version__"]
