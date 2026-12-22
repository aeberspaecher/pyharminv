"""Standard plots for harmonic inversion results (needs matplotlib).

Four pictures explain almost every harmonic inversion result:

* :func:`spectrum_plot`: the Fourier spectrum of the data with the fitted
  spectrum and the line centres on top;
* :func:`pole_plot`: the modes in the complex frequency plane or as poles
  ``z = exp(-1j omega dt)`` around the unit circle;
* :func:`singular_value_plot`: the singular values of the signal's Hankel
  matrix with the cut set by ``tol``, which shows the number of lines and
  the noise floor;
* :func:`residual_plot`: what the fit leaves unexplained.

:func:`overview` draws all four in one figure. For several channels,
:func:`mode_shape_plot` draws the mode shapes. Every function draws into
``ax`` (default: the current axes), returns the axes and passes extra
keyword arguments to the main matplotlib call, so the style can be changed.
For a result with several channels, pass the signal of shape
``(N, n_channels)``: spectrum and residual show the reference channel, the
singular values those of all channels together.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numpy.typing import ArrayLike

from .core import _unit_scale

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from .core import HarmInvResult

__all__ = ["mode_shape_plot", "overview", "pole_plot", "residual_plot",
           "singular_value_plot", "spectrum_plot"]

# colours: data in a neutral grey, the fit and confident modes in one accent,
# a second accent for residuals and the tol cut
_DATA = "#8c8c8c"
_FIT = "#257de0"
_ACCENT = "#f47230"
_FAINT = "#c8c8c8"


def _axes(ax):
    if ax is None:
        import matplotlib.pyplot as plt
        ax = plt.gca()
    return ax


def _quiet(ax):
    """Recessive grid and frame."""
    ax.grid(True, color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _freq_label(frequency_unit):
    return "frequency / Hz" if frequency_unit == "Hz" else "Re ω"


def _dt(result, dt):
    dt = result.info.get("dt") if dt is None else dt
    if dt is None:
        raise ValueError("dt is needed; pass it explicitly")
    return float(dt)


def _channel(result, signal):
    """The samples ``result`` refers to: the reference channel of several."""
    c = np.asarray(signal)
    if c.ndim == 1:
        return c
    n = getattr(result, "n_channels", 1)
    if c.ndim != 2 or c.shape[1] != n:
        raise ValueError(f"signal must have shape (N,) or (N, {n}) for this result")
    return c[:, getattr(result, "ref_channel", 0)]


def _confident(result, max_rel_error):
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = result.error / np.abs(result.omega)
    return ~(rel > max_rel_error)  # a missing estimate counts as confident


def spectrum_plot(result: HarmInvResult, signal: ArrayLike, dt: float | None = None, *,
                  ax: Axes | None = None,
                  frequency_unit: Literal["angular", "Hz"] = "angular",
                  omega_min: float | None = None, omega_max: float | None = None,
                  pad: int = 4, lines: bool = True, **kwargs: Any) -> Axes:
    """Fourier spectrum of the data with the fitted spectrum on top.

    The data spectrum is ``dt * sum_n c_n exp(1j omega n dt)``, the discrete
    version of :meth:`~pyharminv.HarmInvResult.spectrum`, evaluated by a
    zero-padded FFT. Both are drawn as magnitudes on a logarithmic scale.

    Parameters
    ----------
    result : HarmInvResult
        The modes.
    signal : array_like
        The samples the result was computed from.
    dt : float, optional
        Sampling interval; taken from ``result.info["dt"]`` if not given.
    ax : matplotlib.axes.Axes, optional
    frequency_unit : {"angular", "Hz"}, optional
    omega_min, omega_max : float, optional
        Angular frequency range to show; default: the analysed band.
    pad : int, optional
        Zero padding factor of the FFT.
    lines : bool, optional
        Mark the line centres with short ticks at the top.
    **kwargs
        Passed to the ``plot`` call of the fitted spectrum.
    """
    ax = _axes(ax)
    dt = _dt(result, dt)
    scale = _unit_scale(frequency_unit)
    c = _channel(result, signal)
    n_fft = int(pad) * len(c)
    # sum_n c_n exp(+i omega t_n) = n_fft * ifft at omega = 2 pi k / (n_fft dt)
    S = dt * n_fft * np.fft.ifft(c, n_fft)
    w = 2 * np.pi * np.fft.fftfreq(n_fft, dt)
    lo, hi = _band(result, c, dt, omega_min, omega_max)
    m = (w >= lo) & (w <= hi)
    order = np.argsort(w[m])
    w, S = w[m][order], S[m][order]
    fit = result.spectrum(w)

    ax.semilogy(w * scale, np.abs(S), color=_DATA, lw=1.0, label="data (FFT)")
    kwargs.setdefault("color", _FIT)
    kwargs.setdefault("lw", 1.5)
    kwargs.setdefault("label", "fit")
    ax.semilogy(w * scale, np.abs(fit), **kwargs)
    if lines and len(result):
        inside = (result.center >= lo) & (result.center <= hi)
        for x in result.center[inside] * scale:
            ax.axvline(x, ymin=0.94, ymax=1.0, color=_FIT, lw=1.0)
    ax.set_xlim(lo * scale, hi * scale)
    ax.set_xlabel(_freq_label(frequency_unit))
    ax.set_ylabel("|spectrum|")
    ax.legend(frameon=False)
    _quiet(ax)
    return ax


def _band(result, c, dt, omega_min, omega_max):
    windows = result.info.get("windows")
    if windows:
        lo0, hi0 = windows[0][0], windows[-1][1]
    else:
        nyq = np.pi / dt
        lo0, hi0 = (0.0 if result.real else -nyq), nyq
    lo = lo0 if omega_min is None else omega_min
    hi = hi0 if omega_max is None else omega_max
    return lo, hi


def pole_plot(result: HarmInvResult, dt: float | None = None, *, ax: Axes | None = None,
              plane: Literal["omega", "z"] = "omega",
              frequency_unit: Literal["angular", "Hz"] = "angular",
              max_rel_error: float = 0.001, **kwargs: Any) -> Axes:
    """Modes in the complex frequency plane or as poles around the unit circle.

    Marker area grows with ``abs(amplitude)``. Modes whose relative error
    estimate exceeds ``max_rel_error`` are drawn as open grey circles: they
    are usually noise, the ones :meth:`~pyharminv.HarmInvResult.select`
    would remove.

    Parameters
    ----------
    result : HarmInvResult
    dt : float, optional
        Sampling interval, needed for ``plane="z"``; taken from
        ``result.info["dt"]`` if not given.
    ax : matplotlib.axes.Axes, optional
    plane : {"omega", "z"}, optional
        ``"omega"`` plots ``Im omega`` (the decay rate, negative) against
        ``Re omega``. ``"z"`` plots ``z = exp(-1j omega dt)``: decaying
        modes lie inside the unit circle, growing ones outside, and the
        angle is the frequency.
    frequency_unit : {"angular", "Hz"}, optional
        Units of both axes for ``plane="omega"``.
    max_rel_error : float, optional
        Threshold between confident and doubtful modes.
    **kwargs
        Passed to the ``scatter`` call of the confident modes.
    """
    ax = _axes(ax)
    if plane == "z":
        z = np.exp(-1j * result.omega * _dt(result, dt))
        if result.real:  # show the implied mirror poles too
            z = np.concatenate([z, np.conj(z)])
        x, y = z.real, z.imag
        phi = np.linspace(0, 2 * np.pi, 400)
        ax.plot(np.cos(phi), np.sin(phi), color=_FAINT, lw=1.0)
        ax.set_aspect("equal")
        ax.set_xlabel("Re z")
        ax.set_ylabel("Im z")
    elif plane == "omega":
        scale = _unit_scale(frequency_unit)
        x, y = result.omega.real * scale, result.omega.imag * scale
        ax.axhline(0, color=_FAINT, lw=1.0)
        ax.set_xlabel(_freq_label(frequency_unit))
        ax.set_ylabel("Im ω / 2π" if frequency_unit == "Hz" else "Im ω")
    else:
        raise ValueError("plane must be 'omega' or 'z'")

    mag = result.magnitude
    size = 10 + 110 * np.sqrt(mag / mag.max()) if len(mag) else mag
    ok = _confident(result, max_rel_error)
    if plane == "z" and result.real:
        size, ok = np.tile(size, 2), np.tile(ok, 2)
    if np.any(~ok):
        ax.scatter(x[~ok], y[~ok], s=size[~ok], facecolors="none",
                   edgecolors=_DATA, lw=0.8, label="doubtful (large error)")
    kwargs.setdefault("color", _FIT)
    kwargs.setdefault("label", "modes")
    ax.scatter(x[ok], y[ok], s=size[ok], edgecolors="white", linewidths=0.8,
               **kwargs)
    legend = ax.legend(frameon=False)
    for handle in legend.legend_handles:  # same size for both entries
        handle.set_sizes([40])  # type: ignore[union-attr]
    _quiet(ax)
    return ax


def singular_value_plot(signal: ArrayLike, tol: float | None = None, *,
                        ax: Axes | None = None, order: int | None = None, **kwargs: Any) -> Axes:
    """Singular values of the signal's Hankel matrix, with the ``tol`` cut.

    For a sum of ``K`` damped exponentials (``2K`` for a real signal) the
    Hankel matrix has rank ``K``: the first ``K`` singular values carry the
    lines and the rest sit on a plateau set by the noise. ``tol`` should
    lie between the two, near the plateau; this is the rank decision of the
    least-squares Padé solver and, window by window, of filter
    diagonalization.

    Parameters
    ----------
    signal : array_like
        The samples.
    tol : float, optional
        Draw the cut at ``tol`` times the largest singular value.
    ax : matplotlib.axes.Axes, optional
    order : int, optional
        Number of Hankel columns; default ``min(len(signal) // 3, 300)``.
        The plot shows at most this many singular values.
    **kwargs
        Passed to the ``plot`` call.
    """
    from scipy.linalg import hankel, svdvals

    ax = _axes(ax)
    c = np.asarray(signal)
    N = len(c)
    L = min(N // 3, 300) if order is None else int(order)
    if not 1 <= L < N:
        raise ValueError("order must be between 1 and len(signal) - 1")
    # several channels: stacked with equal weight, as in the fit
    chans = c.reshape(N, -1).T
    rms = np.sqrt(np.mean(np.abs(chans) ** 2, axis=1, keepdims=True))
    chans = chans / np.where(rms > 0, rms, 1.0)
    s = svdvals(np.vstack([hankel(x[:N - L], x[N - L - 1:]) for x in chans]))
    s = s / s[0]
    kwargs.setdefault("color", _FIT)
    kwargs.setdefault("marker", "o")
    kwargs.setdefault("ms", 3)
    kwargs.setdefault("lw", 1.0)
    ax.semilogy(np.arange(1, len(s) + 1), s, **kwargs)
    if tol is not None:
        rank = int(np.sum(s > tol))
        ax.axhline(tol, color=_ACCENT, lw=1.0, ls="--")
        # at the right edge of the axes, whatever x range is shown later
        ax.annotate(f"tol = {tol:g}: rank {rank}", (1, tol),
                    xycoords=ax.get_yaxis_transform(), xytext=(-4, 4),
                    textcoords="offset points", ha="right", va="bottom",
                    color="#444444", fontsize="small")
    ax.set_xlabel("index")
    ax.set_ylabel("singular value / largest")
    _quiet(ax)
    return ax


def residual_plot(result: HarmInvResult, signal: ArrayLike, dt: float | None = None, *,
                  ax: Axes | None = None, **kwargs: Any) -> Axes:
    """Residual ``signal - fit`` over time.

    Noise-like residuals mean the model is complete; structure (a decaying
    oscillation, a drift) means a line or a trend was missed. The title
    gives the rms of the residual relative to the rms of the signal, which
    for a good fit is the relative noise level, the natural value for
    ``tol``.

    Parameters
    ----------
    result : HarmInvResult
    signal : array_like
        The samples the result was computed from.
    dt : float, optional
        Sampling interval; taken from ``result.info["dt"]`` if not given.
    ax : matplotlib.axes.Axes, optional
    **kwargs
        Passed to the ``plot`` call (for a complex signal, both parts).
    """
    ax = _axes(ax)
    dt = _dt(result, dt)
    c = _channel(result, signal)
    t = result.t0 + dt * np.arange(len(c))
    r = c - result.reconstruct(t)
    kwargs.setdefault("lw", 0.8)
    if np.iscomplexobj(r):
        ax.plot(t, r.real, color=_ACCENT, label="real part", **kwargs)
        ax.plot(t, r.imag, color=_DATA, label="imaginary part", **kwargs)
        ax.legend(frameon=False)
    else:
        ax.plot(t, r, color=_ACCENT, **kwargs)
    rel = np.sqrt(np.mean(np.abs(r) ** 2) / np.mean(np.abs(c) ** 2))
    # pad: leave room for the axis offset text (e.g. 1e-13) above the plot
    ax.set_title(f"residual, rms {rel:.2g} of the signal", loc="left",
                 fontsize="medium", pad=16)
    ax.set_xlabel("t")
    ax.set_ylabel("signal − fit")
    _quiet(ax)
    return ax


def overview(result: HarmInvResult, signal: ArrayLike, dt: float | None = None, *,
             tol: float | None = None,
             frequency_unit: Literal["angular", "Hz"] = "angular",
             fig: Figure | None = None) -> Figure:
    """All four standard plots in one 2 x 2 figure.

    ``tol`` defaults to ``result.info["tol"]``. Returns the figure.
    """
    import matplotlib.pyplot as plt

    dt = _dt(result, dt)
    if tol is None:
        tol = result.info.get("tol")
    if fig is None:
        fig = plt.figure(figsize=(10, 7), layout="constrained")
    axs = fig.subplots(2, 2)
    spectrum_plot(result, signal, dt, ax=axs[0, 0], frequency_unit=frequency_unit)
    pole_plot(result, dt, ax=axs[0, 1], frequency_unit=frequency_unit)
    singular_value_plot(signal, tol, ax=axs[1, 0])
    residual_plot(result, signal, dt, ax=axs[1, 1])
    return fig


def mode_shape_plot(result: Any, *, positions: ArrayLike | None = None,
                    modes: ArrayLike | None = None, ax: Axes | None = None,
                    frequency_unit: Literal["angular", "Hz"] = "angular",
                    **kwargs: Any) -> Axes:
    """Mode shapes over the sensor positions.

    Each complex mode shape is rotated so that it is as real as possible
    (for a lightly damped structure with proportional damping it is real up
    to a common phase) and drawn as its real part, normalised to a largest
    component of 1. The legend gives each mode's frequency and the
    *complexity*, the fraction of the shape that the rotation leaves in the
    imaginary part: near 0 for a normal mode, larger for noisy or
    non-proportionally damped ones.

    Parameters
    ----------
    result : MultiHarmInvResult or SSIResult
        Anything with ``mode_shape`` (shape ``(K, n_channels)``) and ``omega``.
    positions : array_like, optional
        Sensor positions for the horizontal axis; default 0, 1, 2, ...
    modes : array_like of int, optional
        Which modes to draw; default all.
    """
    ax = _axes(ax)
    shapes = np.atleast_2d(np.asarray(result.mode_shape))
    K, n = shapes.shape
    x = np.arange(n) if positions is None else np.asarray(positions, float)
    idx = np.arange(K) if modes is None else np.atleast_1d(modes)
    scale = _unit_scale(frequency_unit)
    unit = "Hz" if frequency_unit == "Hz" else "rad/time"
    for k in idx:
        phi = shapes[k]
        # the rotation that maximises the real part: half the angle of sum(phi^2)
        rot = np.exp(-0.5j * np.angle(np.sum(phi ** 2)))
        v = phi * rot
        big = np.argmax(np.abs(v.real))
        if v.real[big] < 0:
            v = -v
        norm = np.max(np.abs(v.real)) or 1.0
        complexity = float(np.linalg.norm(v.imag) / (np.linalg.norm(v) or 1.0))
        ax.plot(x, v.real / norm, "o-", ms=5, lw=1.5,
                label=f"{result.omega[k].real * scale:.4g} {unit}  "
                      f"(complexity {complexity:.2f})", **kwargs)
    ax.axhline(0, color=_FAINT, lw=0.8, zorder=0)
    ax.set_xlabel("sensor position" if positions is not None else "channel")
    ax.set_ylabel("mode shape (normalised)")
    ax.legend(fontsize="small")
    _quiet(ax)
    return ax
