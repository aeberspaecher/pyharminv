"""Sliding-window analysis: follow modes as they drift over time.

Structural health monitoring follows natural frequencies and damping over
days and seasons; machine monitoring follows them over run-ups; a struck
tuning fork's pitch glides as it decays. :func:`track_modes` fits
overlapping windows of a long record and links the modes of consecutive
windows into tracks.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import linear_sum_assignment

from .core import HarmInvResult, _check_finite, _unit_scale, harminv

if TYPE_CHECKING:
    from matplotlib.axes import Axes

__all__ = ["ModeTracks", "track_modes"]


@dataclass
class ModeTracks:
    """Modes followed across the windows of a long record.

    Attributes
    ----------
    t : numpy.ndarray
        Centre time of each window from the start of the record, shape ``(n_windows,)``.
    omega : numpy.ndarray
        Complex frequency of each track in each window, shape
        ``(n_windows, n_tracks)``; ``nan`` where the track was not found.
    amplitude : numpy.ndarray
        Amplitudes, referred to the start of each window, same shape.
    error : numpy.ndarray
        Error estimates, same shape.
    results : list of HarmInvResult
        The fit of every window.
    """

    t: np.ndarray
    omega: np.ndarray
    amplitude: np.ndarray
    error: np.ndarray
    results: list = field(default_factory=list, repr=False)

    @property
    def n_tracks(self) -> int:
        """Number of tracks."""
        return self.omega.shape[1]

    @property
    def center(self) -> np.ndarray:
        """Angular frequencies ``Re(omega)``."""
        return self.omega.real

    @property
    def frequency(self) -> np.ndarray:
        """Frequencies in cycles per unit time."""
        return self.omega.real / (2 * np.pi)

    @property
    def width(self) -> np.ndarray:
        """Line widths ``Gamma = -2 Im(omega)``."""
        return -2 * self.omega.imag

    @property
    def Q(self) -> np.ndarray:
        """Quality factors."""
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.omega.real / self.width

    @property
    def damping_ratio(self) -> np.ndarray:
        """Damping ratios ``-Im(omega) / abs(omega)``."""
        with np.errstate(divide="ignore", invalid="ignore"):
            return -self.omega.imag / np.abs(self.omega)

    @property
    def coverage(self) -> np.ndarray:
        """Fraction of windows in which each track was found."""
        return np.mean(np.isfinite(self.omega.real), axis=0)

    def select(self, *, min_coverage: float = 0.0) -> ModeTracks:
        """Keep the tracks found in at least ``min_coverage`` of the windows."""
        keep = self.coverage >= min_coverage
        return ModeTracks(self.t, self.omega[:, keep], self.amplitude[:, keep],
                          self.error[:, keep], self.results)

    def plot(self, quantity: Literal["frequency", "damping_ratio", "Q", "width"] = "frequency",
             *, ax: Axes | None = None, frequency_unit: Literal["angular", "Hz"] = "Hz",
             **kwargs: Any) -> Axes:
        """Plot a quantity of every track against time (needs matplotlib)."""
        from .plot import _axes, _quiet

        ax = _axes(ax)
        if quantity == "frequency":
            y = self.center * _unit_scale(frequency_unit)
            label = "frequency / Hz" if frequency_unit == "Hz" else "Re ω"
        elif quantity == "width":
            y = self.width * _unit_scale(frequency_unit)
            label = "width / Hz" if frequency_unit == "Hz" else "Γ"
        elif quantity in ("damping_ratio", "Q"):
            y = getattr(self, quantity)
            label = "damping ratio" if quantity == "damping_ratio" else "Q"
        else:
            raise ValueError(f"unknown quantity {quantity!r}")
        kwargs.setdefault("marker", "o")
        kwargs.setdefault("ms", 3)
        for k in range(self.n_tracks):
            ax.plot(self.t, y[:, k], **kwargs)
        ax.set_xlabel("time")
        ax.set_ylabel(label)
        _quiet(ax)
        return ax

    def __repr__(self):
        lines = [f"ModeTracks with {self.n_tracks} tracks over {len(self.t)} windows",
                 f"{'mean Re ω':>14} {'range Re ω':>12} {'mean ζ':>10} {'coverage':>9}"]
        for k in range(self.n_tracks):
            w = self.center[:, k]
            ok = np.isfinite(w)
            rng = np.ptp(w[ok]) if ok.any() else np.nan
            lines.append(f"{np.nanmean(w):14.7g} {rng:12.4g} "
                         f"{np.nanmean(self.damping_ratio[:, k]):10.4g} "
                         f"{self.coverage[k]:9.2f}")
        return "\n".join(lines)


def _link(tracks_last, omega, max_jump):
    """Assign the modes ``omega`` to the tracks whose last frequency is given."""
    if len(tracks_last) == 0 or len(omega) == 0:
        return {}
    cost = np.abs(tracks_last[:, None] - omega[None, :])
    ok = np.isfinite(cost) & (cost <= max_jump)
    if not ok.any():
        return {}
    # a forbidden link costs more than all allowed ones together, but is of
    # similar size, so that the allowed costs are not lost in rounding
    big = (min(cost.shape) + 1) * cost[ok].max() + np.finfo(float).tiny
    rows, cols = linear_sum_assignment(np.where(ok, cost, big))
    return {int(c): int(r) for r, c in zip(rows, cols, strict=True) if ok[r, c]}


def track_modes(signal: ArrayLike, dt: float, window: float, *, step: float | None = None,
                max_jump: float | None = None, max_gap: int = 2,
                fit: Callable[[np.ndarray, float], HarmInvResult] | None = None,
                **kwargs: Any) -> ModeTracks:
    """Fit overlapping windows of a record and link the modes into tracks.

    Parameters
    ----------
    signal : array_like
        Samples, shape ``(N,)`` (or ``(N, n_channels)`` with a ``fit`` that
        accepts several channels, such as the default).
    dt : float
        Sampling interval.
    window : float
        Window length, in units of time.
    step : float, optional
        Shift between windows; default half the window.
    max_jump : float, optional
        Largest change of the complex frequency between consecutive windows
        that still continues a track. Default: the Fourier resolution of a
        window, ``2 pi / window``, divided by 4.
    max_gap : int, optional
        A track may be missing in up to this many consecutive windows and
        still be continued.
    fit : callable, optional
        ``fit(segment, dt) -> HarmInvResult``. Default:
        ``harminv(segment, dt, **kwargs)``; use e.g.
        ``lambda y, dt: ssi(y, dt, order=12).select(max_damping=0.1)`` for
        noise-driven data.
    **kwargs
        Passed to :func:`~pyharminv.harminv` when ``fit`` is not given,
        e.g. ``tol``, ``f_min``, ``f_max``. ``allow_growing`` defaults to
        ``True`` here: in a short window a nearly undamped line often comes
        out very slightly growing, and dropping it would break its track.

    Returns
    -------
    ModeTracks
        Tracks sorted by mean frequency. Use :meth:`ModeTracks.select` with
        ``min_coverage`` to drop short-lived tracks of noise.
    """
    y = np.asarray(signal)
    _check_finite(y)
    if dt <= 0 or window <= 0:
        raise ValueError("dt and window must be positive")
    step = window / 2 if step is None else float(step)
    if step <= 0:
        raise ValueError("step must be positive")
    n_win = int(round(window / dt))
    n_step = max(1, int(round(step / dt)))
    if n_win < 8 or n_win > len(y):
        raise ValueError("window must cover at least 8 samples and at most the record")
    if max_jump is None:
        max_jump = 2 * np.pi / window / 4
    if fit is None:
        kwargs.setdefault("allow_growing", True)

        def fit(seg, dt_):
            return harminv(seg, dt_, **kwargs)
    elif kwargs:
        raise ValueError("keyword arguments are only used without fit")

    starts = np.arange(0, len(y) - n_win + 1, n_step)
    results = []
    track_omega: list[list[complex]] = []          # per track: value per window
    track_amp: list[list[complex]] = []
    track_err: list[list[float]] = []
    last = np.zeros(0, complex)                    # last known omega per track
    missing = np.zeros(0, int)                     # consecutive misses per track
    for i, s0 in enumerate(starts):
        r = fit(y[s0:s0 + n_win], dt)
        results.append(r)
        active = missing <= max_gap
        idx_active = np.flatnonzero(active)
        assign = _link(last[idx_active], r.omega, max_jump)
        hit = np.zeros(len(last), bool)
        for col in range(len(r)):
            if col in assign:
                k = int(idx_active[assign[col]])
            else:
                k = len(track_omega)
                track_omega.append([np.nan] * i)
                track_amp.append([np.nan] * i)
                track_err.append([np.nan] * i)
                last = np.append(last, np.nan)
                missing = np.append(missing, 0)
                hit = np.append(hit, False)
            track_omega[k].append(complex(r.omega[col]))
            track_amp[k].append(complex(r.amplitude[col]))
            track_err[k].append(float(r.error[col]))
            last[k] = r.omega[col]
            hit[k] = True
        for k in np.flatnonzero(~hit).tolist():
            track_omega[k].append(np.nan)
            track_amp[k].append(np.nan)
            track_err[k].append(np.nan)
        missing = np.where(hit, 0, missing + 1)

    n_tracks = len(track_omega)
    shape = (len(starts), n_tracks)
    omega = np.array(track_omega, complex).T.reshape(shape)
    amp = np.array(track_amp, complex).T.reshape(shape)
    err = np.array(track_err, float).T.reshape(shape)
    if n_tracks:
        order = np.argsort(np.nanmean(omega.real, axis=0))
        omega, amp, err = omega[:, order], amp[:, order], err[:, order]
    t = (starts + n_win / 2) * dt
    return ModeTracks(t=t, omega=omega, amplitude=amp, error=err, results=results)
