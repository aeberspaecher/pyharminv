"""Harmonic inversion of time signals.

Harmonic inversion decomposes a signal sampled at equidistant times
``t_n = t_0 + n dt`` into a finite sum of damped complex exponentials

.. math::

    c(t) = \\sum_k d_k \\, e^{-i \\omega_k (t - t_0)},
    \\qquad \\omega_k = \\Omega_k - \\tfrac{i}{2} \\Gamma_k ,

with complex frequencies :math:`\\omega_k` and complex amplitudes
:math:`d_k`. Unlike the discrete Fourier transform, the frequencies are not
tied to a grid, so closely spaced and strongly overlapping resonances can be
resolved from short signals. Each term corresponds to a Lorentzian line of
centre :math:`\\Omega_k` and full width at half maximum :math:`\\Gamma_k` in
the spectrum.

Two solvers are provided. The default splits the frequency range into
windows and solves each with the filter diagonalization method of
Mandelshtam and Taylor [3]_, which keeps the local problems small without
discarding any part of the signal and copes well with noise. The alternative
fits the whole band at once with the Padé variant of harmonic inversion
described by Wiersig and Main [1]_, using the robust Padé algorithm of
Gonnet, Güttel and Trefethen [2]_.

References
----------
.. [1] J. Wiersig and J. Main, "Fractal Weyl law for chaotic microcavities:
   Fresnel's laws imply multifractal scattering", Phys. Rev. E 77, 036205
   (2008), section II.
.. [2] P. Gonnet, S. Güttel and L. N. Trefethen, "Robust Padé approximation
   via SVD", SIAM Review 55, 101-117 (2013).
.. [3] V. A. Mandelshtam and H. S. Taylor, "Harmonic inversion of time
   signals and its applications", J. Chem. Phys. 107, 6756 (1997).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numpy.typing import ArrayLike

from .fdm import _fdm_solve, _FDMGrid
from .pade import padeapprox

if TYPE_CHECKING:
    import pandas

__all__ = ["HarmInvResult", "HarmInvWarning", "harminv", "harminv_window"]


class HarmInvWarning(UserWarning):
    """A result that is probably not what was intended.

    Raised, for example, when ``tol`` is below the noise level of the data,
    when strong lines lie close to the Nyquist frequency, or when the signal
    contains an offset. Filter it with :func:`warnings.filterwarnings`
    like any other warning.
    """


def _warn(message, stacklevel=3):
    warnings.warn(message, HarmInvWarning, stacklevel=stacklevel)


_UNITS = ("angular", "Hz")


def _unit_scale(frequency_unit):
    if frequency_unit not in _UNITS:
        raise ValueError(f"frequency_unit must be one of {_UNITS}, "
                         f"not {frequency_unit!r}")
    return 1 / (2 * np.pi) if frequency_unit == "Hz" else 1.0


def _band(omega_min, omega_max, f_min, f_max):
    """Combine the band limits given as angular frequencies or in Hz."""
    if f_min is not None:
        if omega_min is not None:
            raise ValueError("give either omega_min or f_min, not both")
        omega_min = 2 * np.pi * f_min
    if f_max is not None:
        if omega_max is not None:
            raise ValueError("give either omega_max or f_max, not both")
        omega_max = 2 * np.pi * f_max
    return omega_min, omega_max


#: entries of ``info`` that hold one value per mode and follow a selection
_PER_MODE_INFO = frozenset({
    "omega_std", "center_std", "width_std", "Q_std", "amplitude_std", "magnitude_std",
    "cluster_size", "cluster_order", "frequency_std", "damping_std"})


def _select_info(info, idx):
    """Copy of ``info`` for the modes ``idx``."""
    return {k: np.asarray(v)[idx] if k in _PER_MODE_INFO else v for k, v in info.items()}


def _check_finite(x, name="signal"):
    if not np.all(np.isfinite(x)):
        bad = int(np.sum(~np.isfinite(x)))
        raise ValueError(f"{name} contains {bad} NaN or infinite value(s); "
                         "remove or interpolate them first")


@dataclass
class HarmInvResult:
    """Modes found by :func:`harminv`.

    The signal is represented as

    * ``c(t) = sum_k amplitude[k] * exp(-1j * omega[k] * (t - t0))`` for a
      complex input signal, and
    * ``c(t) = Re sum_k amplitude[k] * exp(-1j * omega[k] * (t - t0))`` for a
      real input signal. Only modes with ``Re(omega) >= 0`` are returned in
      that case; their mirror images at ``-conj(omega)`` are implied.

    Attributes
    ----------
    omega : numpy.ndarray
        Complex angular frequencies, sorted by real part. Decaying modes have
        ``Im(omega) < 0``.
    amplitude : numpy.ndarray
        Complex amplitudes.
    error : numpy.ndarray
        Error estimate for each frequency: the distance to the closest pole
        of a second, independent Padé fit of the same window. Genuine modes
        have small errors; spurious ones have errors comparable to their
        spacing. ``nan`` if no estimate could be made.
    real : bool
        Whether the input signal was real.
    t0 : float
        Time of the first sample, the reference time of the amplitudes.
    """

    omega: np.ndarray
    amplitude: np.ndarray
    error: np.ndarray
    real: bool = False
    t0: float = 0.0
    info: dict = field(default_factory=dict, repr=False)

    def __len__(self) -> int:
        return len(self.omega)

    @property
    def center(self) -> np.ndarray:
        """Line centres ``Re(omega)`` (angular frequency)."""
        return self.omega.real

    @property
    def frequency(self) -> np.ndarray:
        """Line centres in cycles per unit time, ``Re(omega) / (2 pi)``."""
        return self.omega.real / (2 * np.pi)

    @property
    def decay_rate(self) -> np.ndarray:
        """Amplitude decay rates ``-Im(omega)``."""
        return -self.omega.imag

    @property
    def width(self) -> np.ndarray:
        """Full widths at half maximum ``Gamma = -2 Im(omega)``."""
        return -2 * self.omega.imag

    @property
    def Q(self) -> np.ndarray:
        """Quality factors ``Re(omega) / Gamma``."""
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.omega.real / self.width

    @property
    def natural_frequency(self) -> np.ndarray:
        """Undamped natural angular frequencies ``abs(omega)``."""
        return np.abs(self.omega)

    @property
    def damping_ratio(self) -> np.ndarray:
        """Damping ratios ``zeta = -Im(omega) / abs(omega)``.

        For a mode of a damped oscillator ``x'' + 2 zeta w0 x' + w0^2 x``
        this is ``zeta``; ``Q = 1 / (2 zeta)`` for weak damping.
        """
        with np.errstate(divide="ignore", invalid="ignore"):
            return -self.omega.imag / np.abs(self.omega)

    @property
    def magnitude(self) -> np.ndarray:
        """Absolute values of the amplitudes."""
        return np.abs(self.amplitude)

    @property
    def phase(self) -> np.ndarray:
        """Phases of the amplitudes."""
        return np.angle(self.amplitude)

    def __getitem__(self, idx: Any) -> HarmInvResult:
        idx = np.atleast_1d(np.arange(len(self))[idx])
        return HarmInvResult(self.omega[idx], self.amplitude[idx],
                             self.error[idx], self.real, self.t0,
                             _select_info(self.info, idx))

    def select(self, *, min_magnitude: float = 0.0, max_error: float = np.inf,
               max_rel_error: float = np.inf, max_width: float = np.inf,
               omega_min: float = -np.inf, omega_max: float = np.inf) -> HarmInvResult:
        """Return the subset of modes that satisfy all given criteria.

        Parameters
        ----------
        min_magnitude : float
            Smallest accepted ``abs(amplitude)``.
        max_error : float
            Largest accepted absolute error estimate.
        max_rel_error : float
            Largest accepted ``error / abs(omega)``.
        max_width : float
            Largest accepted line width ``Gamma``.
        omega_min, omega_max : float
            Accepted range of ``Re(omega)``.
        """
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = self.error / np.abs(self.omega)
        err = np.nan_to_num(self.error, nan=0.0)
        rel = np.nan_to_num(rel, nan=0.0)
        mask = ((self.magnitude >= min_magnitude) & (err <= max_error)
                & (rel <= max_rel_error) & (self.width <= max_width)
                & (self.center >= omega_min) & (self.center <= omega_max))
        return self[mask]

    def modes(self, t: ArrayLike) -> np.ndarray:
        """Contribution of each mode at times ``t``, shape ``(len(t), K)``."""
        t = np.asarray(t, dtype=float)
        return self.amplitude * np.exp(-1j * np.outer(t - self.t0, self.omega))

    def reconstruct(self, t: ArrayLike) -> np.ndarray:
        """Evaluate the fitted signal at times ``t``.

        Returns a real array for real input signals and a complex array
        otherwise.
        """
        s = self.modes(t).sum(axis=1)
        return s.real if self.real else s

    def refine(self, signal: ArrayLike, dt: float, *, max_modes: int = 100, **kwargs: Any
              ) -> HarmInvResult:
        """Polish all modes by nonlinear least squares on the full signal.

        Harmonic inversion gives frequencies and amplitudes close to the
        best fit. Using them as a starting point, this method minimises
        ``sum_n |c_n - model(t_n)|^2`` over all frequencies and amplitudes
        jointly. For white Gaussian noise this is the maximum likelihood
        estimate, whose errors reach the Cramér-Rao bound. Spurious modes
        should be removed with :meth:`select` first.

        Parameters
        ----------
        signal : array_like
            The signal the result was computed from.
        dt : float
            Sampling interval.
        max_modes : int, optional
            Refuse larger problems; the Jacobian has ``4 K`` columns.
        **kwargs
            Passed to :func:`scipy.optimize.least_squares`.

        Returns
        -------
        HarmInvResult
            The refined modes. ``error`` holds the standard deviation of each
            complex frequency estimated from the residual and the Jacobian;
            ``info`` also contains ``omega_std``, ``amplitude_std`` (of the
            complex amplitude), ``magnitude_std`` (of its absolute value), the
            noise estimate ``sigma`` from the residual (standard deviation
            per real component, like the ``noise`` argument of
            :func:`~pyharminv.synthetic_signal`) and the optimizer's result.
        """
        from scipy.optimize import least_squares

        K = len(self)
        if K == 0:
            return self[:]
        if K > max_modes:
            raise ValueError(f"{K} modes exceed max_modes={max_modes}; "
                             "select fewer modes first")
        signal = np.asarray(signal)
        _check_finite(signal)
        tau = dt * np.arange(len(signal))
        # purely damped modes of a real signal keep Re(omega) = 0, Im(d) = 0
        fixed = (self.omega.real == 0) if self.real else np.zeros(K, bool)

        def unpack(p):
            p = p.reshape(4, K)
            return p[0] + 1j * p[1], p[2] + 1j * p[3]

        def model(p):
            w, d = unpack(p)
            E = np.exp(-1j * np.outer(tau, w))
            return E, w, d

        def residual(p):
            E, w, d = model(p)
            r = E @ d - signal
            return r.real if self.real else np.concatenate([r.real, r.imag])

        def jacobian(p):
            E, w, d = model(p)
            dE = E * d
            cols = [-1j * tau[:, None] * dE, tau[:, None] * dE, E, 1j * E]
            J = np.hstack(cols)
            free = np.concatenate([~fixed, np.ones(K, bool), np.ones(K, bool),
                                   ~fixed])
            J[:, ~free] = 0
            return J.real if self.real else np.vstack([J.real, J.imag])

        p0 = np.concatenate([self.omega.real, self.omega.imag,
                             self.amplitude.real, self.amplitude.imag])
        kwargs.setdefault("x_scale", "jac")
        sol = least_squares(residual, p0, jac=jacobian, **kwargs)
        if not sol.success:
            _warn(f"refine: the optimizer did not converge ({sol.message})")

        w, d = unpack(sol.x)
        J = sol.jac
        n_obs, n_par = J.shape
        n_free = n_par - 2 * int(fixed.sum())
        dof = max(1, n_obs - n_free)
        sigma2 = 2 * sol.cost / dof
        keep = np.abs(J).sum(axis=0) > 0
        cov = np.zeros((n_par, n_par))
        cov[np.ix_(keep, keep)] = sigma2 * np.linalg.pinv(J[:, keep].T @ J[:, keep])
        var = np.diag(cov).reshape(4, K)
        omega_std = np.sqrt(var[0] + var[1])
        amp_std = np.sqrt(var[2] + var[3])
        # standard deviation of abs(d), to first order
        phase = np.angle(d)
        c_d = cov[2 * K + np.arange(K), 3 * K + np.arange(K)]
        mag_std = np.sqrt(np.maximum(np.cos(phase) ** 2 * var[2] + np.sin(phase) ** 2 * var[3]
                                     + 2 * np.cos(phase) * np.sin(phase) * c_d, 0))
        noise = np.sqrt(sigma2)
        # Q = -Re(omega) / (2 Im(omega)), to first order with the covariance
        # of the real and imaginary part of each frequency
        idx = np.arange(K)
        c_ri = cov[idx, K + idx]
        with np.errstate(divide="ignore", invalid="ignore"):
            g_r = -1 / (2 * w.imag)
            g_i = w.real / (2 * w.imag ** 2)
            Q_std = np.sqrt(np.maximum(g_r ** 2 * var[0] + g_i ** 2 * var[1]
                                       + 2 * g_r * g_i * c_ri, 0))

        order = np.argsort(w.real)
        info = dict(self.info)
        info.update(omega_std=omega_std[order], amplitude_std=amp_std[order],
                    magnitude_std=mag_std[order],
                    center_std=np.sqrt(var[0])[order],
                    width_std=2 * np.sqrt(var[1])[order], Q_std=Q_std[order],
                    sigma=noise, least_squares=sol)
        return HarmInvResult(omega=w[order], amplitude=d[order],
                             error=omega_std[order], real=self.real,
                             t0=self.t0, info=info)

    def spectrum(self, omega: ArrayLike) -> np.ndarray:
        """Complex spectrum of the fitted signal.

        This is the one-sided Fourier transform
        ``integral_{t0}^{inf} c(t) exp(i omega (t - t0)) dt`` of the fitted
        signal, a sum of complex Lorentzians ``1j * d_k / (omega - omega_k)``.
        For a real signal the mirror modes are included. The real part is the
        absorption-like spectrum, ``abs(...)**2`` the power spectrum.
        """
        w = np.asarray(omega, dtype=float)[..., None]
        if self.real:
            s = 0.5j * self.amplitude / (w - self.omega)
            s = s + 0.5j * np.conj(self.amplitude) / (w + np.conj(self.omega))
        else:
            s = 1j * self.amplitude / (w - self.omega)
        return s.sum(axis=-1)

    def _poles_and_residues(self):
        """Poles and residues of :meth:`spectrum`, mirror modes included."""
        if self.real:
            return (np.concatenate([self.omega, -np.conj(self.omega)]),
                    np.concatenate([0.5j * self.amplitude,
                                    0.5j * np.conj(self.amplitude)]))
        return self.omega, 1j * self.amplitude

    def zeros(self, *, residual: complex = 0.0, max_abs: float | None = None) -> np.ndarray:
        """Complex zeros of :meth:`spectrum`, the anti-resonances.

        The spectrum of the fitted signal is a rational function, a sum of
        poles ``r_k / (omega - omega_k)``. Where neighbouring terms cancel,
        it has zeros. If the signal is the impulse response of a linear
        system, these are the zeros of its transfer function: the
        anti-resonances, the dips between resonances, with ``Re(z)`` their
        position and ``-2 Im(z)`` their width.

        The zeros are the finite eigenvalues of the pencil
        ``([[diag(omega_k), 1], [r^T, residual]], diag(1, ..., 1, 0))``,
        which avoids forming the numerator polynomial.

        Parameters
        ----------
        residual : complex, optional
            Constant added to the spectrum before solving, in the units of
            :meth:`spectrum`. Unlike poles, zeros depend on *all* modes of
            the system: modes outside the analysed range add a slowly
            varying background that shifts the zeros. A constant
            ``residual`` models that background near the zeros of interest,
            like the residual terms of experimental modal analysis. It can
            be estimated as the difference between a measured spectrum and
            :meth:`spectrum` at a frequency away from the lines.
        max_abs : float, optional
            Discard zeros with ``abs(z) > max_abs``. Defaults to 10 times
            the largest ``abs(omega)``; zeros far beyond all poles are not
            determined by the fitted modes.

        Returns
        -------
        numpy.ndarray
            Zeros sorted by real part. For a real signal only zeros with
            ``Re(z) >= 0`` are returned; their mirror images at
            ``-conj(z)`` are implied, as for :attr:`omega`.
        """
        from scipy.linalg import eig

        p, r = self._poles_and_residues()
        n = len(p)
        if n == 0:
            return np.zeros(0, complex)
        A = np.zeros((n + 1, n + 1), complex)
        A[:n, :n] = np.diag(p)
        A[:n, n] = 1
        A[n, :n] = r
        A[n, n] = residual
        B = np.eye(n + 1)
        B[n, n] = 0
        alpha, beta = eig(A, B, right=False, homogeneous_eigvals=True)
        scale = max(np.abs(p).max(), 1e-300)
        if max_abs is None:
            max_abs = 10 * scale
        finite = np.abs(alpha) * 1e-12 < np.abs(beta) * scale
        z = alpha[finite] / beta[finite]
        z = z[np.abs(z) <= max_abs]
        if self.real:
            z = z[z.real >= 0]
        return z[np.argsort(z.real)]

    def table(self, frequency_unit: Literal["angular", "Hz"] = "angular") -> dict[str, np.ndarray]:
        """Mode parameters as a dictionary of columns.

        Parameters
        ----------
        frequency_unit : {"angular", "Hz"}, optional
            ``"angular"`` reports angular frequencies (``Re omega``, in
            radians per unit of ``dt``); ``"Hz"`` reports cycles per unit
            time, i.e. Hz if ``dt`` is in seconds. Widths and errors are
            converted alike.

        Returns
        -------
        dict of numpy.ndarray
            ``frequency`` (line centre), ``width`` (FWHM ``Gamma``),
            ``damping_ratio``, ``Q``, ``magnitude``, ``phase`` and
            ``error``. After :meth:`refine` also the standard deviations
            ``frequency_std``, ``width_std``, ``Q_std`` and
            ``magnitude_std``.
        """
        f = _unit_scale(frequency_unit)
        cols = {"frequency": self.center * f, "width": self.width * f,
                "damping_ratio": self.damping_ratio, "Q": self.Q,
                "magnitude": self.magnitude, "phase": self.phase,
                "error": self.error * f}
        if "center_std" in self.info:
            cols.update(frequency_std=self.info["center_std"] * f,
                        width_std=self.info["width_std"] * f,
                        Q_std=self.info["Q_std"])
            if "magnitude_std" in self.info:
                cols.update(magnitude_std=self.info["magnitude_std"])
        return cols

    def to_dataframe(self, frequency_unit: Literal["angular", "Hz"] = "angular"
                    ) -> pandas.DataFrame:
        """Mode parameters as a :class:`pandas.DataFrame`, one row per mode.

        The columns are those of :meth:`table`; pandas must be installed.
        """
        try:
            import pandas as pd
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise ImportError("to_dataframe needs pandas: pip install pandas") from exc
        df = pd.DataFrame(self.table(frequency_unit))
        df.index.name = "mode"
        return df

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable representation of the modes.

        Complex numbers are split into real and imaginary parts and ``nan``
        becomes ``None``. :meth:`from_dict` restores the result (without
        ``info``). Use it to store results, e.g. ``json.dump(r.to_dict(), f)``.
        """
        def clean(a):
            return [None if not np.isfinite(v) else float(v) for v in np.asarray(a)]

        return {"format": "pyharminv.HarmInvResult", "version": 1,
                "omega_real": clean(self.omega.real),
                "omega_imag": clean(self.omega.imag),
                "amplitude_real": clean(self.amplitude.real),
                "amplitude_imag": clean(self.amplitude.imag),
                "error": clean(self.error), "real": bool(self.real),
                "t0": float(self.t0)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HarmInvResult:
        """Rebuild a result written by :meth:`to_dict`."""
        def arr(key):
            return np.array([np.nan if v is None else v for v in data[key]], float)

        return cls(omega=arr("omega_real") + 1j * arr("omega_imag"),
                   amplitude=arr("amplitude_real") + 1j * arr("amplitude_imag"),
                   error=arr("error"), real=bool(data["real"]),
                   t0=float(data["t0"]))

    def lorentzians(self) -> dict[str, np.ndarray]:
        """Lorentzian line parameters of the modes.

        Returns
        -------
        dict of numpy.ndarray
            ``center`` (Omega), ``fwhm`` (Gamma), ``height`` and ``area``.
            For a mode with real, positive amplitude ``d`` the real part of
            :meth:`spectrum` near the line is
            ``height / (1 + ((omega - center) / (fwhm / 2))**2)``, with
            ``height = 2 d / fwhm`` (``d / fwhm`` for a real signal, whose
            amplitude is split between the line and its mirror) and
            ``area = pi * height * fwhm / 2``. A complex amplitude adds a
            dispersive part; ``height`` then refers to ``abs(d)``.
        """
        gamma = self.width
        mag = self.magnitude / (2 if self.real else 1)
        height = 2 * mag / gamma
        return {"center": self.center, "fwhm": gamma, "height": height,
                "area": np.pi * height * gamma / 2}

    def __repr__(self):
        kind = "real" if self.real else "complex"
        lines = [f"HarmInvResult with {len(self)} modes ({kind} signal)",
                 f"{'omega.real':>14} {'omega.imag':>14} {'Q':>10} {'|d|':>11} "
                 f"{'arg d':>8} {'error':>9}"]
        for w, d, e, q in zip(self.omega, self.amplitude, self.error, self.Q, strict=True):
            lines.append(f"{w.real:14.7g} {w.imag:14.7g} {q:10.4g} {abs(d):11.4g} "
                         f"{np.angle(d):8.4f} {e:9.2g}")
        return "\n".join(lines)


def _pade_modes(c, dt, K, tol):
    """Fit ``c_n = sum_k d_k z_k^n`` with a type (K-1, K) Padé approximant.

    The samples are the Taylor coefficients of
    ``g(x) = sum_n c_n x^n = sum_k d_k / (1 - z_k x)``, so the poles of the
    approximant are ``x_k = 1/z_k`` and the residues are ``-d_k / z_k``.
    """
    pade = padeapprox(c[:2 * K], K - 1, K, tol=tol)
    x = pade.poles
    if x.size == 0:
        return np.zeros(0, complex), np.zeros(0, complex)
    with np.errstate(divide="ignore", invalid="ignore"):
        omega = -1j * np.log(x.astype(complex)) / dt
        d = -pade.residues / x
    ok = np.isfinite(omega) & np.isfinite(d)
    return omega[ok], d[ok]


def _match_error(omega, omega_ref):
    """Distance of each ``omega`` to the closest frequency in ``omega_ref``."""
    if omega_ref.size == 0:
        return np.full(omega.shape, np.inf)
    return np.min(np.abs(omega[:, None] - omega_ref[None, :]), axis=1)


def _lsq_pade_modes(c, dt, L, tol):
    """Least-squares Padé fit of ``c_n = sum_k d_k z_k^n`` from all samples.

    The denominator of a type (nu-1, nu) approximant of ``sum_n c_n x^n``
    is ``q(x) = prod_k (1 - z_k x)``. Here the ``z_k`` are determined from
    all samples: the Hankel matrix of order ``L`` is truncated to its
    numerical rank ``nu`` (singular values below ``tol`` times the largest
    are noise), and the ``z_k`` are the eigenvalues of the shift operator
    on its dominant subspace (matrix pencil method). The amplitudes follow
    from a linear least squares fit to all samples.
    """
    from scipy.linalg import hankel, svd

    N = len(c)
    Y = hankel(c[:N - L], c[N - L - 1:])
    _, s, Vh = svd(Y, full_matrices=False)
    if s[0] == 0:
        return np.zeros(0, complex), np.zeros(0, complex)
    nu = int(np.sum(s > tol * s[0]))
    if nu == 0:
        return np.zeros(0, complex), np.zeros(0, complex)
    # the rows of Vh span the vectors (z_k^j)_j; shifting j by one
    # multiplies by z_k
    V = Vh[:nu].T
    z = np.linalg.eigvals(np.linalg.pinv(V[:-1]) @ V[1:]).astype(complex)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        logz = np.log(z)
        omega = 1j * logz / dt
        ok = np.isfinite(omega)
        logz, omega = logz[ok], omega[ok]
        # amplitudes by least squares, columns scaled to at most 1
        log_scale = np.maximum(0.0, logz.real * (N - 1))
        E = np.exp(np.outer(np.arange(N), logz) - log_scale)
        d, *_ = np.linalg.lstsq(E, c, rcond=None)
        d = d * np.exp(-log_scale)
    ok = np.isfinite(d)
    return omega[ok], d[ok]


def harminv_window(c: ArrayLike, dt: float, *, K: int | None = None, tol: float = 1e-10,
                   error_estimate: bool = True,
                   variant: Literal["least-squares", "robust"] = "least-squares"
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Harmonic inversion of a signal with Padé approximants, without windows.

    Fits ``c_n = sum_k d_k exp(-1j * omega_k * n * dt)`` by reading the
    samples as Taylor coefficients of ``sum_k d_k / (1 - z_k x)``.

    Parameters
    ----------
    c : array_like
        Signal samples.
    dt : float
        Sampling interval.
    K : int, optional
        ``"robust"``: maximum number of modes; the first ``2K`` samples are
        used (default ``len(c) // 2``). ``"least-squares"``: order of the
        Toeplitz matrix used for the rank decision, i.e. the maximum number
        of modes (default ``min(len(c) // 3, 200)``); all samples are used.
    tol : float, optional
        ``"least-squares"``: relative noise level of the signal (singular
        values below ``tol`` times the largest are discarded).
        ``"robust"``: tolerance of :func:`pyharminv.padeapprox`, relative to
        the norm of the samples; about a hundredth of the noise level.
    error_estimate : bool, optional
        Whether to compute error estimates by a second fit of the signal
        with the first sample dropped.
    variant : {"least-squares", "robust"}, optional
        ``"robust"`` is the robust Padé approximant of Gonnet, Güttel and
        Trefethen of type (K-1, K). Its rank reduction lowers the type to
        ``(nu-1, nu)``, which is then determined by the first ``2 nu``
        samples only, so noise is not averaged out. ``"least-squares"``
        (default) determines the denominator of degree ``nu``, i.e. the
        poles, from all samples via a rank-``nu`` truncated SVD of their
        Hankel matrix (the matrix pencil method of Hua and Sarkar) and the
        amplitudes by linear least squares; it is much more accurate for
        noisy data. Both are exact for noise-free signals.

    Returns
    -------
    omega, amplitude, error : numpy.ndarray
        All poles of the approximant, unfiltered.
    """
    c = np.asarray(c)
    if variant == "robust":
        if K is None:
            K = len(c) // 2
        K = int(min(K, len(c) // 2))
        if K < 1:
            raise ValueError("need at least two samples")
        fit = lambda c, K: _pade_modes(c, dt, K, tol)
        K2 = K if len(c) > 2 * K else K - 1
    elif variant == "least-squares":
        if K is None:
            K = min(len(c) // 3, 200)
        K = int(min(K, (len(c) - 1) // 2))
        if K < 1:
            raise ValueError("need at least three samples")
        fit = lambda c, K: _lsq_pade_modes(c, dt, K, tol)
        K2 = min(K, (len(c) - 2) // 2)
    else:
        raise ValueError(f"unknown Padé variant {variant!r}")

    omega, d = fit(c, K)
    if error_estimate and K2 >= 1:
        # second, independent fit: the signal starting one sample later has
        # the same frequencies but different rounding and noise patterns
        omega2, _ = fit(c[1:], K2)
        error = _match_error(omega, omega2)
    else:
        error = np.full(omega.shape, np.nan)
    return omega, d, error


def _geometric_sum(L, N):
    """``sum_{n=0}^{N-1} exp(n L)``, accurate for small ``L``."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        g = np.expm1(N * L) / np.expm1(L)
    return np.where(L == 0, N, g)


def _fit_amplitudes(signal, dt, omega, real, selfmirror, max_direct=4_000_000):
    """Least-squares amplitudes for fixed frequencies on the full signal.

    For a real signal the model is ``Re sum_k a_k z_k^n``, which is linear in
    ``Re(a_k)`` and ``Im(a_k)``; purely damped modes only have a real part.
    Small problems are solved directly; for large ones the normal equations
    are assembled from closed-form geometric sums to save memory.
    """
    N = len(signal)
    K = len(omega)
    lam = -1j * omega * dt          # z_k = exp(lam_k)
    # column scaling: the largest |z_k^n| over the signal
    log_scale = np.maximum(0.0, lam.real * (N - 1))
    osc = ~selfmirror if real else np.ones(K, bool)

    if N * K * (2 if real else 1) <= max_direct:
        n = np.arange(N)
        with np.errstate(over="ignore", invalid="ignore"):
            V = np.exp(np.outer(n, lam) - log_scale)
        if not real:
            sol, *_ = np.linalg.lstsq(V, signal, rcond=None)
            return sol * np.exp(-log_scale)
        A = np.hstack([V.real, -V.imag[:, osc]])
        sol, *_ = np.linalg.lstsq(A, signal.real, rcond=None)
    else:
        # P = V^H V and R = V^T V in closed form
        sc = log_scale[:, None] + log_scale[None, :]
        P = _geometric_sum(np.conj(lam)[:, None] + lam[None, :], N) * np.exp(-sc)
        R = _geometric_sum(lam[:, None] + lam[None, :], N) * np.exp(-sc)
        # V^T c and V^H c, accumulated in blocks of rows
        vt = np.zeros(K, complex)
        vh = np.zeros(K, complex)
        block = max(1, max_direct // max(K, 1))
        for start in range(0, N, block):
            n = np.arange(start, min(N, start + block))
            with np.errstate(over="ignore", invalid="ignore"):
                V = np.exp(np.outer(n, lam) - log_scale)
            vt += V.T @ signal[n]
            vh += V.conj().T @ signal[n]
        if not real:
            sol = _solve_normal(P, vh)
            return sol * np.exp(-log_scale)
        RR = 0.5 * (P + R).real
        II = 0.5 * (P - R).real
        # RI[k, l] = sum_n Re V_nk Im V_nl
        RI = 0.5 * (R + P).imag
        AtA = np.block([[RR, -RI[:, osc]], [-RI[:, osc].T, II[np.ix_(osc, osc)]]])
        Atc = np.concatenate([vt.real, -vt.imag[osc]])
        sol = _solve_normal(AtA, Atc)

    amp = sol[:K].astype(complex)
    amp[osc] += 1j * sol[K:]
    return amp * np.exp(-log_scale)


def _solve_normal(G, b):
    """Solve Hermitian normal equations, ignoring tiny eigenvalues."""
    w, U = np.linalg.eigh(G)
    cutoff = np.max(np.abs(w)) * 1e-13
    inv = np.where(np.abs(w) > cutoff, 1 / np.where(w == 0, 1, w), 0)
    return U @ (inv * (U.conj().T @ b))


def _remove_duplicates(omega, source, offcentre, distance):
    """Mask that drops modes found again by a neighbouring window.

    Of two modes from different windows that are closer than ``distance``,
    the one nearer to the centre of its window is kept.
    """
    keep = np.ones(len(omega), bool)
    order = np.argsort(offcentre)
    for i in order:
        if not keep[i]:
            continue
        dup = ((np.abs(omega - omega[i]) < distance) & (source != source[i])
               & keep)
        dup[i] = False
        keep[dup] = False
    return keep


def _fdm_tiling(N, dt, lo, hi, n_windows, window_width, K, k_max, guard, density):
    """Frequency windows and the shared basis grid of filter diagonalization."""
    if window_width is not None and n_windows is not None:
        raise ValueError("give either n_windows or window_width, not both")
    M = (N - 3) // 2
    resolution = 2 * np.pi / ((M + 1) * dt)
    if window_width is not None:
        n_windows = int(np.ceil((hi - lo) / window_width))
    if n_windows is None:
        n_basis = K if K is not None else k_max
        width_max = n_basis * resolution / (density * (1 + 2 * guard))
        n_windows = int(np.ceil((hi - lo) / width_max))
    n_windows = max(1, int(n_windows))
    width = (hi - lo) / n_windows

    # one equidistant basis grid for all windows; each window uses the
    # grid points within its range extended by the guard bands
    if K is not None:
        step = width * (1 + 2 * guard) / K
    else:
        step = resolution / density
    ext = guard * width
    n_grid = int(np.ceil((hi - lo + 2 * ext) / step))
    phi0 = lo - ext + step / 2

    windows, slices = [], []
    for j in range(n_windows):
        w_lo = lo + j * width
        w_hi = w_lo + width
        i0 = int(np.floor((w_lo - ext - phi0) / step + 0.5))
        i1 = int(np.ceil((w_hi + ext - phi0) / step + 0.5))
        slices.append(slice(max(0, i0), min(n_grid, max(i1, i0 + 2))))
        windows.append((w_lo, w_hi))
    return {"M": M, "resolution": resolution, "width": width, "step": step,
            "ext": ext, "n_grid": n_grid, "phi0": phi0, "windows": windows,
            "slices": slices}


def harminv(signal: ArrayLike, dt: float, *, omega_min: float | None = None,
            omega_max: float | None = None, method: Literal["fdm", "pade"] = "fdm",
            n_windows: int | None = None, window_width: float | None = None,
            K: int | None = None, k_max: int = 150, tol: float = 1e-10,
            guard: float = 0.25, density: float = 1.1, min_magnitude: float | None = None,
            allow_growing: bool = False, refine_amplitudes: bool = True, t0: float = 0.0,
            pade_variant: Literal["least-squares", "robust"] = "least-squares",
            f_min: float | None = None, f_max: float | None = None,
            ref_channel: int = 0) -> HarmInvResult:
    """Harmonic inversion of an equidistantly sampled signal.

    Parameters
    ----------
    signal : array_like
        Real or complex samples ``c(t0 + n dt)``, ``n = 0, ..., N-1``. A
        two-dimensional array of shape ``(N, n_channels)`` holds several
        channels that share their frequencies, e.g. several sensors in a
        free-decay test; they are fitted together and the result is a
        :class:`~pyharminv.multichannel.MultiHarmInvResult` with
        per-channel amplitudes (mode shapes).
    dt : float
        Sampling interval.
    omega_min, omega_max : float, optional
        Range of angular frequencies ``Re(omega)`` to search. Defaults to
        ``[0, pi/dt]`` for real and ``[-pi/dt, pi/dt]`` for complex signals.
    method : {"fdm", "pade"}, optional
        ``"fdm"`` (default) splits the range into frequency windows and
        solves each with filter diagonalization [3]_, which uses the whole
        signal in every window, scales to long signals with many lines and
        is the more robust choice for noisy data. ``"pade"`` fits the whole
        band at once with a Padé approximant as in [1]_, [2]_ (see
        ``pade_variant``); its cost grows like the cube of the number of
        samples, so it suits signals of up to a few hundred or thousand
        samples, and it ignores the frequency range and window options
        except for discarding modes outside the range.
    n_windows : int, optional
        Number of frequency windows for FDM.
    window_width : float, optional
        Width of each window, alternative to ``n_windows``. By default the
        windows are chosen so that each needs about ``k_max`` basis functions.
    K : int, optional
        FDM: number of basis functions per window. Padé: maximum number of
        modes, see :func:`harminv_window`.
    k_max : int, optional
        Size of the local problems when choosing defaults.
    tol : float, optional
        Relative noise level of the data, which sets the rank decisions:
        ``1e-10`` (default) suits clean synthetic data; for measured data use
        the ratio of the noise standard deviation to the rms of the signal,
        or somewhat less. Too large a value loses weak or broad lines; too
        small a value adds spurious weak modes, which can be removed with
        :meth:`HarmInvResult.select`. (The robust Padé variant is more
        sensitive and internally uses ``tol / 100``.)
    guard : float, optional
        FDM: each window's basis extends by this fraction of the window width
        on both sides; only modes inside the window proper are kept.
    density : float, optional
        FDM: basis density relative to the Fourier resolution.
    min_magnitude : float, optional
        Discard modes with ``abs(amplitude)`` below this value. Defaults to
        ``1e-8`` times the largest sample magnitude.
    allow_growing : bool, optional
        Keep modes with ``Im(omega) > 0``. They are usually artefacts.
    refine_amplitudes : bool, optional
        Recompute all amplitudes jointly by linear least squares on the full
        signal with the frequencies held fixed. Recommended; it makes the
        amplitudes consistent across windows.
    t0 : float, optional
        Time of the first sample; amplitudes refer to it.
    pade_variant : {"least-squares", "robust"}, optional
        Padé solver variant, see :func:`harminv_window`. ``"least-squares"``
        uses all samples and is much more accurate for noisy data;
        ``"robust"`` is the classical (robust) Padé approximant from the
        first samples, as in [1]_.
    f_min, f_max : float, optional
        Frequency range in cycles per unit time (Hz if ``dt`` is in
        seconds), an alternative to ``omega_min`` and ``omega_max``.
    ref_channel : int, optional
        Several channels only: the channel that ``amplitude`` and the
        methods of the result refer to.

    Returns
    -------
    HarmInvResult
        ``info`` records the solver settings and, for FDM, ``rank_fraction``
        (the fraction of basis functions kept) and ``noise_floor`` (the
        median singular value relative to the largest, roughly a tenth of
        the relative noise level of the data).

    Warns
    -----
    HarmInvWarning
        If ``tol`` is far below the noise level (more than three quarters
        of the basis functions were kept, so many modes fit noise), if strong lines lie within 5 %
        of the Nyquist frequency (possible aliasing), if a real signal
        contains an offset or a very slow trend, or if strong growing modes
        were discarded (a non-stationary signal or a wrong ``dt``).

    References
    ----------
    .. [1] J. Wiersig and J. Main, Phys. Rev. E 77, 036205 (2008).
    .. [2] P. Gonnet, S. Güttel and L. N. Trefethen, SIAM Review 55, 101
       (2013).
    .. [3] V. A. Mandelshtam and H. S. Taylor, J. Chem. Phys. 107, 6756
       (1997).
    """
    signal = np.asarray(signal)
    if signal.ndim == 2:
        if refine_amplitudes is False or pade_variant != "least-squares":
            raise ValueError("several channels need refine_amplitudes=True and the "
                             "least-squares Padé variant")
        from .multichannel import _harminv_multichannel

        return _harminv_multichannel(
            signal, dt, omega_min=omega_min, omega_max=omega_max, method=method,
            n_windows=n_windows, window_width=window_width, K=K, k_max=k_max, tol=tol,
            guard=guard, density=density, min_magnitude=min_magnitude,
            allow_growing=allow_growing, t0=t0, f_min=f_min, f_max=f_max,
            ref_channel=ref_channel)
    if signal.ndim != 1:
        raise ValueError("signal must be one- or two-dimensional")
    _check_finite(signal)
    omega_min, omega_max = _band(omega_min, omega_max, f_min, f_max)
    N = len(signal)
    if N < 4:
        raise ValueError("signal needs at least four samples")
    if dt <= 0:
        raise ValueError("dt must be positive")
    real = not np.iscomplexobj(signal)
    signal_c = signal.astype(complex)

    nyq = np.pi / dt
    band_lo = 0.0 if real else -nyq
    lo = band_lo if omega_min is None else float(omega_min)
    hi = nyq if omega_max is None else float(omega_max)
    if not hi > lo:
        raise ValueError("omega_max must be larger than omega_min")

    if method not in ("pade", "fdm"):
        raise ValueError(f"unknown method {method!r}")

    if min_magnitude is None:
        min_magnitude = 1e-8 * np.max(np.abs(signal_c))

    windows = []
    diagnostics = {}
    if method == "pade":
        pade_tol = tol / 100 if pade_variant == "robust" else tol
        omega, amp, err = harminv_window(signal_c, dt, K=K, tol=pade_tol,
                                         variant=pade_variant)
        windows.append((lo, hi))
    else:
        tiling = _fdm_tiling(N, dt, lo, hi, n_windows, window_width, K, k_max,
                             guard, density)
        M, resolution, ext, width = (tiling[k] for k in ("M", "resolution", "ext", "width"))
        windows = tiling["windows"]
        grid = _FDMGrid(signal_c, dt, tiling["phi0"], tiling["step"], tiling["n_grid"], M)
        preps = [grid.prepare(sl) for sl in tiling["slices"]]

        # the singular value threshold refers to the whole signal, so that
        # windows without strong lines do not fit noise
        s_ref = max(p["s"][0] for p in preps)

        # accept modes slightly beyond each window, so that a line on a
        # window boundary is never missed, and resolve duplicates below
        margin = 0.5 * ext
        omegas, amps, errors, offcentres = [], [], [], []
        n_kept = sum(int(np.sum(p["s"] > tol * s_ref)) for p in preps)
        n_basis_total = sum(len(p["s"]) for p in preps)
        rank_fraction = n_kept / n_basis_total
        noise_floor = float(np.median(np.concatenate([p["s"] for p in preps]))) / s_ref
        diagnostics = {"rank_fraction": rank_fraction, "noise_floor": noise_floor}
        if rank_fraction > 0.75:
            _warn(f"tol={tol:g} is probably below the noise level: "
                  f"{rank_fraction:.0%} of the basis functions were kept, so "
                  "many modes fit noise. Set tol to the relative noise level "
                  f"of the data (the singular values suggest about "
                  f"{10 * noise_floor:.1g}) or remove weak modes with select().")
        for prep, (w_lo, w_hi) in zip(preps, windows, strict=True):
            w, d, e = _fdm_solve(prep, tol * s_ref)
            inside = (w.real >= w_lo - margin) & (w.real <= w_hi + margin)
            omegas.append(w[inside])
            amps.append(d[inside])
            errors.append(e[inside])
            offcentres.append(np.abs(w[inside].real - 0.5 * (w_lo + w_hi)) / width)
        omega = np.concatenate(omegas)
        amp = np.concatenate(amps)
        err = np.concatenate(errors)
        offcentre = np.concatenate(offcentres)
        source = np.concatenate([np.full(len(o), j) for j, o in enumerate(omegas)])
        keep = _remove_duplicates(omega, source, offcentre, resolution)
        omega, amp, err = omega[keep], amp[keep], err[keep]

    # a real signal yields pairs (omega, -conj(omega)); keep one of each.
    # Purely damped modes (Re(omega) = 0) are their own mirror images; they
    # are found with a tiny real part of either sign, which is set to zero.
    zero_tol = 1e-8 * nyq
    if real:
        selfmirror = np.abs(omega.real) < zero_tol
        omega = np.where(selfmirror, 1j * omega.imag, omega)
        lo = max(lo, 0.0)

    # keep the requested band and physically sensible modes
    keep = (omega.real >= lo) & (omega.real <= hi) & np.isfinite(amp)
    if not allow_growing:
        _warn_growing(omega[keep], amp[keep], err[keep], zero_tol)
        # undamped modes (an offset, a pure tone) may come out with a
        # growth rate at rounding level; they are not growing
        keep &= omega.imag <= zero_tol
        tone = (omega.imag > 0) & (np.abs(omega.real) >= zero_tol)
        omega = np.where(tone, omega.real + 0j, omega)
    omega, amp, err = omega[keep], amp[keep], err[keep]

    # a real signal is c_n = sum_k d_k z_k^n + conj(d_k) conj(z_k)^n
    # = Re sum_k 2 d_k z_k^n, with purely damped modes counted once
    selfmirror = (omega.real == 0) if real else np.zeros(len(omega), bool)
    if refine_amplitudes and omega.size:
        amp = _fit_amplitudes(signal_c, dt, omega, real, selfmirror)
    elif real:
        amp = np.where(selfmirror, amp, 2 * amp)

    keep = np.abs(amp) >= min_magnitude
    omega, amp, err = omega[keep], amp[keep], err[keep]
    _check_result(omega, amp, err, real, dt, N)

    order = np.argsort(omega.real)
    return HarmInvResult(omega=omega[order], amplitude=amp[order],
                         error=err[order], real=real, t0=t0,
                         info={"method": method, "windows": windows,
                               "tol": tol, "dt": dt, **diagnostics})


def _relative_magnitude(amp):
    """``abs(amp)`` relative to the strongest mode; the largest over the channels."""
    mag = np.abs(amp)
    if mag.ndim == 1:
        # reshape(len(amp), -1) fails when no modes are left
        mag = mag[:, np.newaxis]
    top = mag.max(axis=0, initial=0.0)
    return np.max(mag / np.where(top > 0, top, 1.0), axis=1, initial=0.0)


def _growing(omega, err, zero_tol):
    # spurious growing poles are common but have large error estimates
    return (omega.imag > zero_tol) & (err < 1e-3 * np.abs(omega))


def _warn_growing(omega, amp, err, zero_tol, stacklevel=4,
                  hint="the signal may be non-stationary or dt wrong"):
    """Warn about strong growing modes that are about to be discarded.

    ``amp`` has shape ``(K,)`` or ``(K, n_channels)``.
    """
    n = int(np.sum(_growing(omega, err, zero_tol) & (_relative_magnitude(amp) > 0.1)))
    if n:
        _warn(f"{n} strong growing mode(s) were discarded; {hint}. "
              "Use allow_growing=True to see them.", stacklevel=stacklevel)


def _check_result(omega, amp, err, real, dt, N, stacklevel=4):
    """Warn about strong modes that point to a problem with the data.

    ``amp`` has shape ``(K,)`` or ``(K, n_channels)``; a mode is strong if it
    is strong in any channel.
    """
    if not omega.size:
        return
    mag = _relative_magnitude(amp)
    # strong, well-determined lines (a missing error estimate counts as
    # small); noise near the band edge can give strong modes with relative
    # errors of 1e-3, genuine lines have far smaller ones
    strong = (mag > 0.1) & ~(err > 1e-4 * np.abs(omega))
    nyq = np.pi / dt
    if np.any(strong & (np.abs(omega.real) > 0.95 * nyq)):
        _warn("strong lines within 5 % of the Nyquist frequency pi/dt; they "
              "may be aliased. Sample faster or low-pass filter before sampling.",
              stacklevel=stacklevel)
    if real:
        resolution = 2 * np.pi / (N * dt)
        offset = ((omega.real == 0) & (-2 * omega.imag < resolution)
                  & (mag > 0.1))
        if np.any(offset):
            _warn("the signal contains an offset or a slow trend, fitted as a "
                  "non-oscillating mode; remove it with remove_mean(), or with "
                  "highpass(), which unlike detrend() does not bias decaying "
                  "signals.", stacklevel=stacklevel)
