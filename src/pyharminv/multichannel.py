"""Harmonic inversion of several signals that share their frequencies.

In a free-decay test with several sensors, every channel is a sum of the
same damped modes with channel-specific amplitudes,

    c_a(t) = sum_k d_ka exp(-i omega_k t),

and the amplitudes ``d_ka`` over the channels ``a`` are the mode shapes.
Fitting each channel separately gives slightly different frequencies per
channel and misses modes that are weak in a channel. Fitting all channels
together uses that the poles are common: the per-channel matrices of filter
diagonalization (or the Hankel matrices of the least-squares Padé method)
are stacked, so their shift-invariant structure is shared, and one
eigenvalue problem gives one set of frequencies. The amplitudes then follow
per channel by linear least squares.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy.linalg import eig, hankel, svd

from .core import (
    HarmInvResult,
    _band,
    _check_finite,
    _check_result,
    _fdm_tiling,
    _fit_amplitudes,
    _growing,
    _match_error,
    _remove_duplicates,
    _select_info,
    _warn,
    _warn_growing,
)
from .fdm import _FDMGrid

__all__ = ["MultiHarmInvResult"]


@dataclass(repr=False)
class MultiHarmInvResult(HarmInvResult):
    """Modes common to several channels, found by :func:`~pyharminv.harminv`.

    Channel ``a`` is represented as
    ``c_a(t) = sum_k amplitudes[k, a] * exp(-1j * omega[k] * (t - t0))``
    (the real part of it for real signals), with the conventions of
    :class:`~pyharminv.HarmInvResult`. All methods of that class refer to
    the reference channel ``ref_channel``, whose amplitudes are
    ``amplitude``; :meth:`channel` gives the result for any channel.

    Attributes
    ----------
    amplitudes : numpy.ndarray
        Complex amplitudes, shape ``(K, n_channels)``.
    ref_channel : int
        The channel that ``amplitude`` and the inherited methods refer to.
    """

    amplitudes: np.ndarray = None  # type: ignore[assignment]  # set in __post_init__
    ref_channel: int = 0

    def __post_init__(self):
        if self.amplitudes is None:
            self.amplitudes = self.amplitude.reshape(-1, 1).astype(complex)

    @property
    def n_channels(self) -> int:
        """Number of channels."""
        return self.amplitudes.shape[1]

    @property
    def mode_shape(self) -> np.ndarray:
        """Mode shapes, ``amplitudes`` normalised to a largest component of 1.

        For an impulse response measured at several points these are the
        complex mode shapes (up to a factor per mode); compare them with
        :func:`~pyharminv.mac`.
        """
        if self.amplitudes.size == 0:
            return self.amplitudes.copy()
        idx = np.argmax(np.abs(self.amplitudes), axis=1)
        ref = self.amplitudes[np.arange(len(self)), idx]
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.amplitudes / ref[:, None]

    def channel(self, a: int) -> HarmInvResult:
        """The modes as a :class:`~pyharminv.HarmInvResult` of channel ``a``."""
        return HarmInvResult(self.omega.copy(), self.amplitudes[:, a].copy(),
                             self.error.copy(), self.real, self.t0, dict(self.info))

    def mac(self, other: Any = None) -> np.ndarray:
        """Modal assurance criterion between the mode shapes.

        With no argument, the ``K x K`` auto-MAC matrix; otherwise the MAC
        between these mode shapes and those of ``other`` (a result with a
        ``mode_shape`` attribute, or an array of shapes ``(K2, n_channels)``).
        """
        from .subspace import mac

        b = self.mode_shape if other is None else getattr(other, "mode_shape", other)
        return mac(self.mode_shape, b)

    def reconstruct_all(self, t: Any) -> np.ndarray:
        """All channels of the fitted signal at times ``t``, shape ``(len(t), n_channels)``."""
        t = np.asarray(t, dtype=float)
        e = np.exp(-1j * np.outer(t - self.t0, self.omega))
        s = e @ self.amplitudes
        return s.real if self.real else s

    def __getitem__(self, idx: Any) -> MultiHarmInvResult:
        idx = np.atleast_1d(np.arange(len(self))[idx])
        return MultiHarmInvResult(self.omega[idx], self.amplitude[idx], self.error[idx],
                                  self.real, self.t0, _select_info(self.info, idx),
                                  amplitudes=self.amplitudes[idx],
                                  ref_channel=self.ref_channel)

    def select(self, *, min_magnitude: float = 0.0, max_error: float = np.inf,
               max_rel_error: float = np.inf, max_width: float = np.inf,
               omega_min: float = -np.inf, omega_max: float = np.inf
               ) -> MultiHarmInvResult:
        """Return the subset of modes that satisfy all given criteria.

        As :meth:`pyharminv.HarmInvResult.select`, except that
        ``min_magnitude`` applies to the largest ``abs(amplitudes)`` over
        all channels, so a mode strong in any channel is kept.
        """
        sub = HarmInvResult.select(self, max_error=max_error, max_rel_error=max_rel_error,
                                   max_width=max_width, omega_min=omega_min,
                                   omega_max=omega_max)
        assert isinstance(sub, MultiHarmInvResult)
        peak = np.max(np.abs(sub.amplitudes), axis=1, initial=0.0)
        return sub[peak >= min_magnitude]

    def refine(self, signal: Any, dt: float, *, max_modes: int = 100, **kwargs: Any
              ) -> MultiHarmInvResult:
        """Polish the common frequencies by nonlinear least squares on all channels.

        Minimises the sum over channels of ``sum_n |c_a(t_n) - model_a(t_n)|^2
        / sigma_a^2`` over the frequencies, with the amplitudes of every
        channel eliminated by linear least squares at each step (variable
        projection). ``sigma_a`` is the noise level of channel ``a``,
        estimated from the residual of the starting fit, so quiet and noisy
        sensors are weighted correctly. For white Gaussian noise this is the
        maximum likelihood estimate of the common frequencies. Remove
        spurious modes with :meth:`select` first.

        Parameters
        ----------
        signal : array_like
            The signals the result was computed from, shape ``(N, n_channels)``.
        dt : float
            Sampling interval.
        max_modes : int, optional
            Refuse larger problems.
        **kwargs
            Passed to :func:`scipy.optimize.least_squares`.

        Returns
        -------
        MultiHarmInvResult
            The refined modes; ``error`` holds the standard deviation of each
            frequency, and ``info`` also ``omega_std``, ``center_std``,
            ``width_std``, ``Q_std``, the per-channel noise estimate
            ``sigma`` and the optimizer's result.
        """
        from scipy.optimize import least_squares

        K = len(self)
        if K == 0:
            return self[:]
        if K > max_modes:
            raise ValueError(f"{K} modes exceed max_modes={max_modes}; "
                             "select fewer modes first")
        Y = np.asarray(signal)
        if Y.ndim != 2 or Y.shape[1] != self.n_channels:
            raise ValueError("signal must have shape (N, n_channels)")
        _check_finite(Y)
        tau = dt * np.arange(len(Y))
        fixed = (self.omega.real == 0) if self.real else np.zeros(K, bool)

        def design(w):
            E = np.exp(-1j * np.outer(tau, w))
            if not self.real:
                return E
            return np.hstack([E.real, -E.imag[:, ~fixed]])

        def amplitudes(A):
            sol, *_ = np.linalg.lstsq(A, Y if not self.real else Y.real, rcond=None)
            if not self.real:
                return sol
            d = sol[:K].astype(complex)
            d[~fixed] += 1j * sol[K:]
            return d

        def raw_residual(w):
            A = design(w)
            sol, *_ = np.linalg.lstsq(A, Y if not self.real else Y.real, rcond=None)
            return A @ sol - (Y if not self.real else Y.real)

        sigma = np.sqrt(np.mean(np.abs(raw_residual(self.omega)) ** 2, axis=0))
        sigma = np.where(sigma > 0, sigma, np.max(sigma, initial=1.0) or 1.0)

        def unpack(p):
            return p[:K] + 1j * p[K:]

        def residual(p):
            r = raw_residual(unpack(p)) / sigma
            r = r.ravel()
            return r if self.real else np.concatenate([r.real, r.imag])

        p0 = np.concatenate([self.omega.real, self.omega.imag])
        lower = np.full(2 * K, -np.inf)
        upper = np.full(2 * K, np.inf)
        # purely damped modes of real signals stay on the imaginary axis
        lower[:K][fixed] = -1e-300
        upper[:K][fixed] = 1e-300
        p0[:K][fixed] = 0.0
        kwargs.setdefault("x_scale", "jac")
        sol = least_squares(residual, p0, bounds=(lower, upper) if fixed.any()
                            else (-np.inf, np.inf), **kwargs)
        if not sol.success:
            _warn(f"refine: the optimizer did not converge ({sol.message})")
        w = unpack(sol.x)
        w = np.where(fixed, 1j * w.imag, w)
        amps = amplitudes(design(w))

        J = sol.jac
        dof = max(1, J.shape[0] - J.shape[1])
        s2 = 2 * sol.cost / dof
        cov = s2 * np.linalg.pinv(J.T @ J)
        var = np.diag(cov)
        var_r, var_i = var[:K], var[K:]
        idx = np.arange(K)
        c_ri = cov[idx, K + idx]
        with np.errstate(divide="ignore", invalid="ignore"):
            g_r = -1 / (2 * w.imag)
            g_i = w.real / (2 * w.imag ** 2)
            Q_std = np.sqrt(np.maximum(g_r ** 2 * var_r + g_i ** 2 * var_i
                                       + 2 * g_r * g_i * c_ri, 0))
        omega_std = np.sqrt(var_r + var_i)
        order = np.argsort(w.real)
        info = dict(self.info)
        info.update(omega_std=omega_std[order], center_std=np.sqrt(var_r)[order],
                    width_std=2 * np.sqrt(var_i)[order], Q_std=Q_std[order],
                    sigma=sigma * np.sqrt(s2), least_squares=sol)
        return MultiHarmInvResult(omega=w[order], amplitude=amps[order, self.ref_channel],
                                  error=omega_std[order], real=self.real, t0=self.t0,
                                  info=info, amplitudes=amps[order],
                                  ref_channel=self.ref_channel)

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable representation, see :meth:`HarmInvResult.to_dict`."""
        d = super().to_dict()
        d["format"] = "pyharminv.MultiHarmInvResult"
        d["amplitudes_real"] = self.amplitudes.real.tolist()
        d["amplitudes_imag"] = self.amplitudes.imag.tolist()
        d["ref_channel"] = int(self.ref_channel)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MultiHarmInvResult:
        """Rebuild a result written by :meth:`to_dict`."""
        base = HarmInvResult.from_dict(data)
        amps = np.array(data["amplitudes_real"], float) + 1j * np.array(
            data["amplitudes_imag"], float)
        amps = amps.reshape(len(base), -1)
        return cls(base.omega, base.amplitude, base.error, base.real, base.t0,
                   amplitudes=amps, ref_channel=int(data["ref_channel"]))

    def __repr__(self):
        kind = "real" if self.real else "complex"
        lines = [f"MultiHarmInvResult with {len(self)} modes, {self.n_channels} channels "
                 f"({kind} signals)",
                 f"{'omega.real':>14} {'omega.imag':>14} {'Q':>10} {'max |d|':>11} "
                 f"{'error':>9}"]
        peak = np.max(np.abs(self.amplitudes), axis=1, initial=0.0)
        for w, p, e, q in zip(self.omega, peak, self.error, self.Q, strict=True):
            lines.append(f"{w.real:14.7g} {w.imag:14.7g} {q:10.4g} {p:11.4g} {e:9.2g}")
        return "\n".join(lines)


def _stacked_solve(S, W, s, Vh, threshold, dt):
    """Common poles of stacked FDM matrices ``S[p]`` (channels stacked by rows)."""
    r = int(np.sum(s > threshold))
    if r == 0:
        return np.zeros(0, complex), np.zeros(0)
    P = Vh[:r].conj().T
    Q = W[:, :r]
    A1 = (Q.conj().T @ S[1] @ P) / s[:r, None]
    u, y = eig(A1)
    A2 = (Q.conj().T @ S[2] @ P) / s[:r, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        u2 = np.diag(np.linalg.solve(y, A2 @ y))
        omega = 1j * np.log(u) / dt
        error = np.abs(u2 - u ** 2) / (2 * np.abs(u) * dt)
    ok = np.isfinite(omega)
    return omega[ok], error[ok]


def _stacked_pencil(C, dt, L, tol):
    """Common poles of the vertically stacked Hankel matrices of the channels."""
    N = C.shape[1]
    Y = np.vstack([hankel(c[:N - L], c[N - L - 1:]) for c in C])
    _, s, Vh = svd(Y, full_matrices=False)
    if s[0] == 0:
        return np.zeros(0, complex)
    nu = int(np.sum(s > tol * s[0]))
    if nu == 0:
        return np.zeros(0, complex)
    V = Vh[:nu].T
    z = np.linalg.eigvals(np.linalg.pinv(V[:-1]) @ V[1:]).astype(complex)
    with np.errstate(divide="ignore", invalid="ignore"):
        omega = 1j * np.log(z) / dt
    return omega[np.isfinite(omega)]


def _harminv_multichannel(signal: np.ndarray, dt: float, *, omega_min, omega_max,
                          method: Literal["fdm", "pade"], n_windows, window_width, K,
                          k_max, tol, guard, density, min_magnitude, allow_growing,
                          t0, f_min, f_max, ref_channel) -> MultiHarmInvResult:
    _check_finite(signal)
    omega_min, omega_max = _band(omega_min, omega_max, f_min, f_max)
    N, n_ch = signal.shape
    if N < 4:
        raise ValueError("signal needs at least four samples")
    if dt <= 0:
        raise ValueError("dt must be positive")
    if not -n_ch <= ref_channel < n_ch:
        raise ValueError("ref_channel out of range")
    ref_channel = ref_channel % n_ch
    real = not np.iscomplexobj(signal)
    chans = signal.T.astype(complex)                       # (n_channels, N)
    rms = np.sqrt(np.mean(np.abs(chans) ** 2, axis=1))
    if np.any(rms == 0):
        raise ValueError("a channel is identically zero")
    # equal weight for every channel, so that a quiet sensor still counts
    weighted = chans / rms[:, None]

    nyq = np.pi / dt
    lo = (0.0 if real else -nyq) if omega_min is None else float(omega_min)
    hi = nyq if omega_max is None else float(omega_max)
    if not hi > lo:
        raise ValueError("omega_max must be larger than omega_min")

    diagnostics: dict[str, Any] = {}
    if method == "pade":
        L = K if K is not None else min(N // 3, 200)
        omega = _stacked_pencil(weighted, dt, L, tol)
        omega_b = _stacked_pencil(weighted[:, 1:], dt, L, tol)
        err = _match_error(omega, omega_b)
        windows = [(lo, hi)]
    elif method == "fdm":
        tiling = _fdm_tiling(N, dt, lo, hi, n_windows, window_width, K, k_max,
                             guard, density)
        M, resolution, ext, width = (tiling[k] for k in ("M", "resolution", "ext", "width"))
        windows = tiling["windows"]
        grids = [_FDMGrid(c, dt, tiling["phi0"], tiling["step"], tiling["n_grid"], M)
                 for c in weighted]
        stacks = []
        for sl in tiling["slices"]:
            mats = [g.matrices(sl)[0] for g in grids]
            S = {p: np.vstack([m[p] for m in mats]) for p in (0, 1, 2)}
            W, s, Vh = svd(S[0], full_matrices=False)
            stacks.append((S, W, s, Vh))
        s_ref = max(st[2][0] for st in stacks)
        n_kept = sum(int(np.sum(st[2] > tol * s_ref)) for st in stacks)
        n_basis = sum(len(st[2]) for st in stacks)
        rank_fraction = n_kept / n_basis
        noise_floor = float(np.median(np.concatenate([st[2] for st in stacks]))) / s_ref
        diagnostics = {"rank_fraction": rank_fraction, "noise_floor": noise_floor}
        if rank_fraction > 0.75:
            _warn(f"tol={tol:g} is probably below the noise level: "
                  f"{rank_fraction:.0%} of the basis functions were kept, so "
                  "many modes fit noise. Set tol to the relative noise level "
                  f"of the data (the singular values suggest about "
                  f"{10 * noise_floor:.1g}) or remove weak modes with select().", stacklevel=4)
        margin = 0.5 * ext
        omegas, errors, offcentres = [], [], []
        for (S, W, s, Vh), (w_lo, w_hi) in zip(stacks, windows, strict=True):
            w, e = _stacked_solve(S, W, s, Vh, tol * s_ref, dt)
            inside = (w.real >= w_lo - margin) & (w.real <= w_hi + margin)
            omegas.append(w[inside])
            errors.append(e[inside])
            offcentres.append(np.abs(w[inside].real - 0.5 * (w_lo + w_hi)) / width)
        omega = np.concatenate(omegas)
        err = np.concatenate(errors)
        source = np.concatenate([np.full(len(o), j) for j, o in enumerate(omegas)])
        keep = _remove_duplicates(omega, source, np.concatenate(offcentres), resolution)
        omega, err = omega[keep], err[keep]
    else:
        raise ValueError(f"unknown method {method!r}")

    return _finalize(omega, err, chans, dt, real=real, lo=lo, hi=hi,
                     allow_growing=allow_growing, min_magnitude=min_magnitude, t0=t0,
                     ref_channel=ref_channel, stacklevel=6,
                     info={"method": method, "windows": windows, "tol": tol, "dt": dt,
                           "n_channels": n_ch, **diagnostics})


def _finalize(omega, err, chans, dt, *, real, lo, hi, allow_growing, min_magnitude, t0,
              ref_channel, info, stacklevel=5):
    """Candidate poles to a result: band, mirror images, amplitudes, selection.

    ``chans`` has shape ``(n_channels, N)``; ``stacklevel`` is that of the
    warnings.
    """
    n_ch, N = chans.shape
    nyq = np.pi / dt
    zero_tol = 1e-8 * nyq
    if real:
        omega = np.where(np.abs(omega.real) < zero_tol, 1j * omega.imag, omega)
        lo = max(lo, 0.0)

    def amplitudes(w):
        selfmirror = (w.real == 0) if real else np.zeros(len(w), bool)
        return np.column_stack([_fit_amplitudes(c, dt, w, real, selfmirror) for c in chans])

    keep = (omega.real >= lo) & (omega.real <= hi)
    if not allow_growing:
        if np.any(_growing(omega[keep], err[keep], zero_tol)):
            _warn_growing(omega[keep], amplitudes(omega[keep]), err[keep], zero_tol,
                          stacklevel=stacklevel)
        keep &= omega.imag <= zero_tol
        tone = (omega.imag > 0) & (np.abs(omega.real) >= zero_tol)
        omega = np.where(tone, omega.real + 0j, omega)
    omega, err = omega[keep], err[keep]

    amps = amplitudes(omega) if omega.size else np.zeros((0, n_ch), complex)

    # a mode is kept if it is significant in at least one channel
    peak = np.max(np.abs(chans), axis=1)
    rel = np.abs(amps) / np.where(peak > 0, peak, 1.0)[None, :]
    if min_magnitude is None:
        keep = np.max(rel, axis=1, initial=0.0) >= 1e-8
    else:
        keep = np.max(np.abs(amps), axis=1, initial=0.0) >= min_magnitude
    omega, err, amps = omega[keep], err[keep], amps[keep]
    if omega.size:
        _check_result(omega, amps, err, real, dt, N, stacklevel=stacklevel)

    order = np.argsort(omega.real)
    return MultiHarmInvResult(omega=omega[order], amplitude=amps[order, ref_channel],
                              error=err[order], real=real, t0=t0, info=info,
                              amplitudes=amps[order], ref_channel=ref_channel)
