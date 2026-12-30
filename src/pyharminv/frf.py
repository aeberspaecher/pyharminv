"""Modes from frequency response functions: rational fits with AAA.

When a measurement gives a frequency response function (FRF) rather than a
time signal, as from a shaker test, an impedance analyser, a network
analyser or a transmission spectrum, the modes are the poles of a rational
function fitted to the samples. :func:`aaa` is the adaptive
Antoulas-Anderson algorithm of Nakatsukasa, Sète and Trefethen [1]_, in the
set-valued form of Lietaert et al. [2]_ for several FRFs with common poles;
:func:`frf_modes` turns its poles and residues into the same result classes
as :func:`~pyharminv.harminv`.

Conventions
-----------
For an impulse response ``h(t) = sum_k d_k exp(-1j omega_k t)`` (``t >= 0``)
the FRF in the engineering and NumPy sign convention,
``H(w) = int h(t) exp(-1j w t) dt``, is

``H(w) = sum_k d_k / (1j (w + omega_k))``,

so the poles of ``H`` lie at ``-omega_k``. With ``sign=+1``,
``H(w) = int h(t) exp(+1j w t) dt = sum_k 1j d_k / (w - omega_k)``, the
convention of physics and of :meth:`~pyharminv.HarmInvResult.spectrum`.
A real ``h`` has ``H(-w) = conj(H(w))``: FRFs measured at positive
frequencies only are mirrored to negative ones before the fit.

A constant is fitted in addition to the poles. It describes a direct path
from input to output (an instantaneous part ``c delta(t)`` of the impulse
response): the mass line of an accelerance, or the background of a
transmission spectrum with Fano lines. It also absorbs part of the modes
outside the measured band.

References
----------
.. [1] Y. Nakatsukasa, O. Sète and L. N. Trefethen, "The AAA algorithm for
   rational approximation", SIAM J. Sci. Comput. 40, A1494 (2018).
.. [2] P. Lietaert, K. Meerbergen, J. Pérez and B. Vandereycken, "Automatic
   rational approximation and linearization of nonlinear eigenvalue
   problems", IMA J. Numer. Anal. 42, 1087 (2022).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import eig, lstsq, svd

from .core import (
    HarmInvResult,
    _band,
    _check_finite,
    _match_error,
    _unit_scale,
    _warn,
    _warn_growing,
)
from .multichannel import MultiHarmInvResult

__all__ = ["AAAResult", "aaa", "frf_modes", "poles_on_line"]


@dataclass
class AAAResult:
    """A rational function in barycentric form, as fitted by :func:`aaa`.

    ``r(z) = (sum_j w_j f_j / (z - z_j)) / (sum_j w_j / (z - z_j))``, with
    one column of ``f_j`` per approximated function.

    Attributes
    ----------
    support : numpy.ndarray
        Support points ``z_j``, shape ``(m,)``.
    values : numpy.ndarray
        Function values at the support points, shape ``(m, n_functions)``.
    weights : numpy.ndarray
        Barycentric weights ``w_j``, shape ``(m,)``.
    errors : numpy.ndarray
        Relative rms error on the sample points after each step.
    """

    support: np.ndarray
    values: np.ndarray
    weights: np.ndarray
    errors: np.ndarray = field(repr=False)

    @property
    def degree(self) -> int:
        """Degree ``m - 1`` of numerator and denominator."""
        return len(self.support) - 1

    def __call__(self, z: ArrayLike) -> np.ndarray:
        """Evaluate at ``z``; shape ``z.shape + (n_functions,)``."""
        z = np.asarray(z, complex)
        zz = z.reshape(-1)
        with np.errstate(divide="ignore", invalid="ignore"):
            C = 1 / (zz[:, None] - self.support[None, :])
            out = (C @ (self.weights[:, None] * self.values)) / (C @ self.weights)[:, None]
        # exact values at the support points
        hit = np.flatnonzero(np.isin(zz, self.support))
        for i in hit:
            out[i] = self.values[np.flatnonzero(self.support == zz[i])[0]]
        return out.reshape(z.shape + (self.values.shape[1],))

    def poles(self) -> np.ndarray:
        """Poles, the finite eigenvalues of the arrowhead pencil."""
        m = len(self.support)
        if m < 2:
            return np.zeros(0, complex)
        E = np.zeros((m + 1, m + 1), complex)
        E[0, 1:] = self.weights
        E[1:, 0] = 1
        E[1:, 1:] = np.diag(self.support)
        B = np.eye(m + 1, dtype=complex)
        B[0, 0] = 0
        ev = eig(E, B, right=False)
        return ev[np.isfinite(ev)]

    def residues(self, poles: np.ndarray | None = None) -> np.ndarray:
        """Residues at the poles, shape ``(n_poles, n_functions)``.

        Computed as ``N(p) / D'(p)`` from the barycentric numerator and
        denominator.
        """
        p = self.poles() if poles is None else np.asarray(poles, complex)
        C = 1 / (p[:, None] - self.support[None, :])
        N = C @ (self.weights[:, None] * self.values)
        dD = -(C**2) @ self.weights
        return N / dD[:, None]


def aaa(z: ArrayLike, F: ArrayLike, *, tol: float = 1e-13, max_degree: int = 100) -> AAAResult:
    """Rational approximation of sampled functions by the AAA algorithm.

    Support points are added greedily where the current approximation is
    worst; the barycentric weights minimise the linearised least squares
    error on the remaining samples (the smallest right singular vector of
    the Loewner matrix). With several functions (columns of ``F``) the
    Loewner matrices are stacked, so all functions share the denominator
    and hence the poles.

    Parameters
    ----------
    z : array_like
        Sample points, shape ``(M,)``, distinct.
    F : array_like
        Values, shape ``(M,)`` or ``(M, n_functions)``.
    tol : float, optional
        Stop when the rms error on the samples, relative to the largest
        ``abs(F)`` of each function (the largest over the functions), is
        below ``tol``. Set it to the relative noise level for measured data.
    max_degree : int, optional
        Largest degree.

    Returns
    -------
    AAAResult
    """
    z = np.asarray(z, complex).ravel()
    F = np.asarray(F, complex)
    F = F.reshape(len(z), -1) if F.ndim == 1 else F
    if F.ndim != 2 or F.shape[0] != len(z):
        raise ValueError("F must have shape (len(z),) or (len(z), n_functions)")
    _check_finite(F, "F")
    _check_finite(z, "z")
    if len(np.unique(z)) != len(z):
        raise ValueError("the sample points must be distinct")
    M, C = F.shape
    scale = np.max(np.abs(F), axis=0)
    scale[scale == 0] = 1
    Fs = F / scale
    mask = np.ones(M, bool)
    R = np.tile(Fs.mean(axis=0), (M, 1))
    idx: list[int] = []
    errors = []
    w = np.zeros(0, complex)
    for _ in range(min(max_degree + 1, M - 1)):
        err = np.max(np.abs(Fs - R), axis=1)
        err[~mask] = 0
        errors.append(np.sqrt(np.mean(err[mask] ** 2)))
        if errors[-1] <= tol:
            break
        j = int(np.argmax(err))
        idx.append(j)
        mask[j] = False
        zj, fj = z[idx], Fs[idx]
        Cm = 1 / (z[mask][:, None] - zj[None, :])
        L = np.concatenate([(Fs[mask][:, c:c + 1] - fj[None, :, c]) * Cm for c in range(C)])
        # only the right singular vectors are needed: the R factor has them too
        _, _, Vh = svd(np.linalg.qr(L, mode="r"), full_matrices=False)
        w = Vh[-1].conj()
        R = Fs.copy()
        num = Cm @ (w[:, None] * fj)
        den = Cm @ w
        R[mask] = num / den[:, None]
    else:
        err = np.max(np.abs(Fs - R), axis=1)
        errors.append(np.sqrt(np.mean(err[mask] ** 2)))
    if not idx:
        # a constant: one support point with any weight
        idx, w = [0], np.ones(1, complex)
        F = np.tile(F.mean(axis=0), (M, 1))
    return AAAResult(z[idx], F[idx], w, np.array(errors))


def poles_on_line(z: ArrayLike, F: ArrayLike, width: float, *, margin: float | None = None,
                  x_range: tuple[float, float] | None = None, tol: float = 1e-13,
                  max_degree: int = 100) -> np.ndarray:
    """Poles of sampled functions along a line, from AAA fits on windows.

    The range of ``Re z`` is cut into intervals of ``width``. For each
    interval, :func:`aaa` is fitted to the samples within ``margin`` on
    either side of it, and only the poles whose real part falls inside the
    interval are kept. Each fit then sees only the poles near it, so its
    degree stays small: for long records with many poles this is much
    faster than one global fit (whose cost grows with the cube of the
    degree), while a pole near the edge of a window, which a fit places
    poorly, is taken from the neighbouring window instead.

    This is the windowed search for zeros of determinants and resonances
    from samples on or below the real axis (sample ``1/f``, on the line
    ``Im z = -shift`` for poles deeper than their spacing). For noisy data
    it brings no gain: then the noise, not the degree, limits the fit.

    Parameters
    ----------
    z : array_like
        Sample points on a line parallel to the real axis, shape ``(M,)``,
        distinct.
    F : array_like
        Values, shape ``(M,)`` or ``(M, n_functions)`` (common poles).
    width : float
        Length of the intervals in ``Re z``; a few times the spacing of
        the poles, so that each window holds of the order of ten.
    margin : float, optional
        Samples taken on either side of an interval; default ``width``.
        It should exceed the distance of the poles from the line.
    x_range : (float, float), optional
        Range of ``Re`` of the returned poles; default that of ``z``.
    tol : float, optional
        Relative rms accuracy of the fits, relative to the largest
        ``abs(F)`` over all samples (not per window); for measured data the
        relative noise level.
    max_degree : int, optional
        Largest degree of each fit.

    Returns
    -------
    numpy.ndarray
        The poles, sorted by real part. Spurious poles (Froissart doublets,
        or poles that only approximate a background) are included as with
        :func:`aaa`.
    """
    z = np.asarray(z, complex).ravel()
    F = np.asarray(F, complex)
    F = F.reshape(len(z), -1) if F.ndim == 1 else F
    if F.ndim != 2 or F.shape[0] != len(z):
        raise ValueError("F must have shape (len(z),) or (len(z), n_functions)")
    if not width > 0:
        raise ValueError("width must be positive")
    margin = float(width) if margin is None else float(margin)
    if margin < 0:
        raise ValueError("margin must not be negative")
    x = z.real
    a, b = (float(x.min()), float(x.max())) if x_range is None else map(float, x_range)
    if not b > a:
        raise ValueError("x_range must be an increasing pair")
    n = max(1, int(np.ceil((b - a) / width)))
    edges = np.linspace(a, b, n + 1)
    scale = float(np.max(np.abs(F))) or 1.0
    found = []
    for i in range(n):
        lo, hi = edges[i], edges[i + 1]
        sel = (x >= lo - margin) & (x <= hi + margin)
        if np.count_nonzero(sel) < 4:
            continue
        zs, Fs = z[sel], F[sel]
        c = 0.5 * (zs.real.min() + zs.real.max()) + 1j * zs.imag.mean()
        s = float(np.max(np.abs(zs - c))) or 1.0
        local = float(np.max(np.abs(Fs))) or 1.0
        fit = aaa((zs - c) / s, Fs, tol=tol * scale / local, max_degree=max_degree)
        p = fit.poles() * s + c
        inside = (p.real >= lo) & ((p.real < hi) | ((i == n - 1) & (p.real <= hi)))
        found.append(p[inside])
    p = np.concatenate(found) if found else np.zeros(0, complex)
    return p[np.argsort(p.real)]


def _residues_lsq(w, H, poles):
    """Fit ``H(w) ~ c + sum_k r_k / (w - p_k)`` by linear least squares.

    Returns the residues, the constants ``c`` (one per column of ``H``) and
    the model at the samples.
    """
    A = np.hstack([1 / (w[:, None] - poles[None, :]), np.ones((len(w), 1))])
    # columns of equal size: far poles give columns that are almost constant
    norm = np.linalg.norm(A, axis=0)
    coef, *_ = lstsq(A / norm, H)
    coef = coef / norm[:, None]
    return coef[:-1], coef[-1], A @ coef


def frf_modes(frf: ArrayLike, freq: ArrayLike, *,
              frequency_unit: Literal["angular", "Hz"] = "angular", sign: int = -1,
              real: bool = True, tol: float = 1e-8, max_degree: int = 100,
              omega_min: float | None = None, omega_max: float | None = None,
              f_min: float | None = None, f_max: float | None = None,
              allow_growing: bool = False, min_magnitude: float = 0.0,
              ref_channel: int = 0, window: float | None = None) -> HarmInvResult:
    """Modes from one or several frequency response functions.

    Fits a rational function to the FRF samples with :func:`aaa` and
    returns its poles as modes, with the amplitudes of the impulse
    response, so that the result is directly comparable with
    :func:`~pyharminv.harminv` of that impulse response. The residues are
    refitted by linear least squares with all poles fixed (out-of-band and
    spurious poles included, which then act as residual terms), together
    with a constant for a direct path or background.

    Parameters
    ----------
    frf : array_like
        FRF samples, shape ``(M,)``, or ``(M, n_channels)`` for several
        FRFs with common poles (several responses, or the entries of an FRF
        matrix).
    freq : array_like
        Frequencies of the samples, shape ``(M,)``, distinct.
    frequency_unit : {"angular", "Hz"}, optional
        Unit of ``freq``. Results are angular frequencies in either case.
    sign : {-1, +1}, optional
        Sign of the exponent in the Fourier transform that defines the FRF;
        ``-1`` (default) is the engineering and NumPy convention, see the
        module documentation.
    real : bool, optional
        Whether the impulse response is real (default). The FRF is then
        mirrored to negative frequencies and only modes with
        ``Re(omega) >= 0`` are returned.
    tol : float, optional
        Relative accuracy of the AAA fit; set it to the relative noise level
        of the FRF.
    max_degree : int, optional
        Largest degree of the rational function.
    omega_min, omega_max, f_min, f_max : float, optional
        Band of the returned modes; default the band of ``freq``.
    allow_growing : bool, optional
        Return growing modes too.
    min_magnitude : float, optional
        Smallest ``abs(amplitude)`` (largest over the channels) of a
        returned mode.
    ref_channel : int, optional
        Reference channel for several FRFs.
    window : float, optional
        For long FRFs with many modes: find the poles with
        :func:`poles_on_line` on intervals of this width (in the unit of
        ``freq``), a few times the mode spacing, instead of one global fit;
        ``max_degree`` then applies to each window. Much faster when the
        global fit would need a degree of more than about a hundred and the
        noise is low; the residues and the constant are still fitted to the
        whole FRF. Each window stops as soon as it reaches ``tol``, so the
        modes are as accurate as ``tol`` asks and no more: lower it for
        noise-free data.

    Returns
    -------
    HarmInvResult or MultiHarmInvResult
        ``error`` is the distance of each pole to the closest pole of a
        second fit to every other sample. ``info`` holds the ``aaa`` result
        (None with ``window``)
        (in the frequency variable ``w / info["frequency_scale"]``) and the
        relative ``rms_residual`` of the fit, and ``direct``, the fitted
        constant of each FRF (in the ``sign=-1`` convention for a real
        response, where it is real).

    Warns
    -----
    HarmInvWarning
        If the AAA fit stops at ``max_degree``, if poles and constant do not
        describe the FRF (the amplitudes are then unreliable), or if strong
        growing modes were discarded.
    """
    if sign not in (-1, 1):
        raise ValueError("sign must be -1 or +1")
    H = np.asarray(frf, complex)
    one_channel = H.ndim == 1
    H = H.reshape(len(H), -1) if one_channel else H
    w = np.asarray(freq, float).ravel() / _unit_scale(frequency_unit)
    if H.ndim != 2 or H.shape[0] != len(w):
        raise ValueError("frf must have shape (len(freq),) or (len(freq), n_channels)")
    _check_finite(H, "frf")
    _check_finite(w, "freq")
    if len(w) < 4:
        raise ValueError("need at least 4 frequency samples")
    if not 0 <= ref_channel < H.shape[1]:
        raise ValueError("ref_channel out of range")
    # to the convention H(w) = sum_k d_k / (1j (w + omega_k)): poles at -omega_k
    if sign == 1:
        H = np.conj(H) if real else H
        w_fit = w if real else -w
    else:
        w_fit = w
    if real:
        if np.any(w_fit < 0):
            raise ValueError("with real=True give the FRF at non-negative frequencies only")
        pos = w_fit > 0
        w_all = np.concatenate([-w_fit[pos][::-1], w_fit])
        H_all = np.concatenate([np.conj(H[pos][::-1]), H])
    else:
        w_all, H_all = w_fit, H
    omega_min, omega_max = _band(omega_min, omega_max, f_min, f_max)
    # the poles -omega_k lie near the fitted frequencies
    lo_d, hi_d = (0.0, float(np.max(w_fit))) if real else (-float(np.max(w_fit)),
                                                           -float(np.min(w_fit)))
    lo = lo_d if omega_min is None else float(omega_min)
    hi = hi_d if omega_max is None else float(omega_max)

    scale = float(np.max(np.abs(w_all)))            # well-conditioned support points
    power = np.mean(np.abs(H_all) ** 2) or 1.0
    if window is None:
        fit = aaa(w_all / scale, H_all, tol=tol, max_degree=max_degree)
        poles = fit.poles() * scale
        if fit.errors[-1] > tol and fit.degree >= max_degree:
            _warn(f"the AAA fit reached max_degree={max_degree} with a relative error of "
                  f"{fit.errors[-1]:.2g} > tol={tol:g}; for noisy data set tol to the "
                  "relative noise level")
        half = aaa(w_all[::2] / scale, H_all[::2], tol=tol, max_degree=max_degree).poles() * scale
        rms_aaa = np.sqrt(np.mean(np.abs(H_all - fit(w_all / scale)) ** 2) / power)
        degree = fit.degree
    else:
        width = float(window) / _unit_scale(frequency_unit)
        if not width > 0:
            raise ValueError("window must be positive")
        # poles at -omega_k for omega_k in the data band (and in the band
        # mirrored to negative frequencies for a real response)
        rng = ((-float(np.max(w_fit)), -float(np.min(w_fit[w_fit > 0]))) if real
               else (float(np.min(w_all)), float(np.max(w_all))))
        kw = dict(margin=width, x_range=rng, tol=tol, max_degree=max_degree)
        poles = poles_on_line(w_all, H_all, width, **kw)
        half = poles_on_line(w_all[::2], H_all[::2], width, **kw)
        if real:  # the mirror poles conj(omega_k) at positive frequencies
            poles = np.concatenate([poles, -np.conj(poles)])
            half = np.concatenate([half, -np.conj(half)])
        fit, rms_aaa, degree = None, 0.0, None
    resid, direct, model = _residues_lsq(w_all, H_all, poles)
    rms = np.sqrt(np.mean(np.abs(H_all - model) ** 2) / power)
    if window is not None and rms > max(10 * tol, 0.01):
        _warn(f"poles and a constant leave a relative residual of {rms:.2g}: the windows "
              "may be too short for the line widths, or the FRF may contain a term that "
              "grows with frequency")
    if window is None and rms > 0.01 and rms > 10 * rms_aaa:
        _warn(f"poles and a constant leave a relative residual of {rms:.2g}, the rational "
              f"fit only {rms_aaa:.2g}: the frequencies are reliable, the amplitudes are "
              "not. The FRF may contain a term that grows with frequency.")

    omega = -poles
    d = 1j * resid                       # d_k = 1j r_k
    err = _match_error(poles, half)
    keep = (omega.real >= lo) & (omega.real <= hi)
    if real:
        keep &= omega.real >= 0
        d = 2 * d
    if not allow_growing:
        # an undamped mode may come out with a growth rate at rounding level
        zero_tol = 1e-10 * scale
        _warn_growing(omega[keep], d[keep], err[keep], zero_tol,
                      hint="noise can turn a line much narrower than the frequency "
                           "spacing into a growing one")
        keep &= omega.imag <= zero_tol
        omega = np.where(omega.imag > 0, omega.real + 0j, omega)
    omega, d, err = omega[keep], d[keep], err[keep]
    if min_magnitude > 0:
        ok = np.max(np.abs(d), axis=1) >= min_magnitude
        omega, d, err = omega[ok], d[ok], err[ok]
    srt = np.argsort(omega.real)
    omega, d, err = omega[srt], d[srt], err[srt]
    info = {"method": "aaa", "aaa": fit, "frequency_scale": scale,
            "rms_residual": float(rms), "direct": direct.real if real else direct,
            "degree": degree, "window": window}
    res = MultiHarmInvResult(omega, d[:, ref_channel], err, real, 0.0, info,
                             amplitudes=d, ref_channel=ref_channel)
    if one_channel:
        out = res.channel(0)
        out.info = info
        return out
    return res
