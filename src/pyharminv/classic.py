"""ESPRIT and the eigensystem realization algorithm (ERA).

Two classic subspace methods, for comparison with :func:`~pyharminv.harminv`
and as cross-checks:

* :func:`esprit` (Roy and Kailath [1]_) estimates the poles from the
  rotational invariance of the signal subspace of a Hankel matrix of the
  samples, here in the total least squares form. It is the standard method
  of signal processing and array processing.
* :func:`era` (Juang and Pappa [2]_) builds a block Hankel matrix of impulse
  responses (Markov parameters) with several outputs and inputs, and
  realises a minimal state-space model from its SVD. It is the standard
  method of structural dynamics for impulse and free-decay tests.

Both return the same result classes as :func:`~pyharminv.harminv`, with
amplitudes fitted by linear least squares to the full record, so all
methods can be compared directly.

References
----------
.. [1] R. Roy and T. Kailath, "ESPRIT - estimation of signal parameters via
   rotational invariance techniques", IEEE Trans. Acoust. Speech Signal
   Process. 37, 984 (1989).
.. [2] J.-N. Juang and R. S. Pappa, "An eigensystem realization algorithm for
   modal parameter identification and model reduction", J. Guid. Control
   Dyn. 8, 620 (1985).
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import eigvals, hankel, qr, svd

from .core import HarmInvResult, _band, _check_finite, _match_error, _warn
from .multichannel import MultiHarmInvResult, _finalize

__all__ = ["era", "esprit"]


def _as_result(res: MultiHarmInvResult, one_channel: bool) -> HarmInvResult:
    if not one_channel:
        return res
    r = res.channel(0)
    r.info = dict(res.info)
    return r


def _prepare(signal, dt, omega_min, omega_max, f_min, f_max):
    if dt <= 0:
        raise ValueError("dt must be positive")
    _check_finite(signal)
    omega_min, omega_max = _band(omega_min, omega_max, f_min, f_max)
    real = not np.iscomplexobj(signal)
    nyq = np.pi / dt
    lo = (0.0 if real else -nyq) if omega_min is None else float(omega_min)
    hi = nyq if omega_max is None else float(omega_max)
    if not hi > lo:
        raise ValueError("omega_max must be larger than omega_min")
    return real, lo, hi


def _rank(s, order, tol):
    if s.size == 0 or s[0] == 0:
        return 0
    n = int(np.sum(s > tol * s[0])) if order is None else int(order)
    return min(n, len(s))


def _esprit_poles(C, dt, L, order, tol, variant):
    N = C.shape[1]
    Y = np.vstack([hankel(c[:N - L], c[N - L - 1:]) for c in C])
    _, s, Vh = svd(Y, full_matrices=False)
    r = _rank(s, order, tol)
    if variant == "tls":
        r = min(r, L // 2)      # the TLS problem has 2 r unknown directions in L rows
    if r == 0:
        return np.zeros(0, complex), s
    # rows of Vh span the vectors (z_k^l)_l; shifting l multiplies by z_k
    W = Vh[:r].T
    W1, W2 = W[:-1], W[1:]
    if variant == "ls":
        Phi = np.linalg.lstsq(W1, W2, rcond=None)[0]
    else:
        # total least squares: both W1 and W2 carry noise
        _, _, Vh2 = svd(np.hstack([W1, W2]), full_matrices=False)
        V2 = Vh2.conj().T
        Phi = -V2[:r, r:] @ np.linalg.inv(V2[r:, r:])
    z = eigvals(Phi).astype(complex)
    with np.errstate(divide="ignore", invalid="ignore"):
        omega = 1j * np.log(z) / dt
    return omega[np.isfinite(omega)], s


def esprit(signal: ArrayLike, dt: float, order: int | None = None, *, tol: float = 1e-10,
           L: int | None = None, variant: Literal["tls", "ls"] = "tls",
           omega_min: float | None = None, omega_max: float | None = None,
           f_min: float | None = None, f_max: float | None = None,
           allow_growing: bool = False, min_magnitude: float | None = None,
           t0: float = 0.0, ref_channel: int = 0) -> HarmInvResult:
    """Harmonic inversion with ESPRIT.

    The samples (of every channel) form a Hankel matrix with ``L + 1``
    columns. Its dominant right singular vectors span the vectors
    ``(1, z_k, z_k^2, ...)``; dropping the last and the first component
    gives two matrices related by ``diag(z_k)``, which is solved for in the
    total least squares sense (``variant="tls"``) or by ordinary least
    squares (``"ls"``, which is the matrix pencil method of
    ``harminv(method="pade")``).

    Parameters
    ----------
    signal : array_like
        Samples, shape ``(N,)`` or ``(N, n_channels)`` for several channels
        with common frequencies.
    dt : float
        Sampling interval.
    order : int, optional
        Number of complex exponentials (two per real oscillation). By
        default the number of singular values above ``tol`` times the
        largest. At most ``L // 2`` for ``variant="tls"``.
    tol : float, optional
        Relative noise level, as in :func:`~pyharminv.harminv`.
    L : int, optional
        Number of lags; default ``min(N // 3, 200)``.
    variant : {"tls", "ls"}, optional
        Total or ordinary least squares.
    omega_min, omega_max, f_min, f_max, allow_growing, min_magnitude, t0, ref_channel
        As for :func:`~pyharminv.harminv`.

    Returns
    -------
    HarmInvResult or MultiHarmInvResult
        ``error`` is the distance to the closest pole of a second fit
        without the first sample; ``info["singular_values"]`` holds the
        singular values of the Hankel matrix.

    Warns
    -----
    HarmInvWarning
        If ``tol`` is far below the noise level, so that most singular
        values were kept, and as :func:`~pyharminv.harminv` for strong lines
        near the Nyquist frequency, offsets and strong growing modes.
    """
    y = np.asarray(signal)
    one = y.ndim == 1
    if y.ndim not in (1, 2):
        raise ValueError("signal must be one- or two-dimensional")
    Y = y[:, None] if one else y
    N = len(Y)
    if N < 8:
        raise ValueError("signal needs at least eight samples")
    if variant not in ("tls", "ls"):
        raise ValueError(f"unknown variant {variant!r}")
    real, lo, hi = _prepare(Y, dt, omega_min, omega_max, f_min, f_max)
    chans = Y.T.astype(complex)
    rms = np.sqrt(np.mean(np.abs(chans) ** 2, axis=1))
    if np.any(rms == 0):
        raise ValueError("a channel is identically zero")
    w = chans / rms[:, None]
    L = min(N // 3, 200) if L is None else int(L)
    if not 1 <= L < N - 2:
        raise ValueError("L must be between 1 and N - 3")
    if variant == "tls" and L < 2:
        raise ValueError('variant="tls" needs L >= 2')
    if variant == "tls" and order is not None and order > L // 2:
        raise ValueError(f"order must be at most L // 2 = {L // 2} for variant=\"tls\"; "
                         "increase L")
    omega, s = _esprit_poles(w, dt, L, order, tol, variant)
    if order is None:
        rank = _rank(s, None, tol)
        if rank > 0.75 * len(s) or (variant == "tls" and rank > L // 2):
            # just above the plateau of the noise
            level = 3 * float(np.median(s)) / s[0]
            _warn(f"tol={tol:g} is probably below the noise level: {rank} of {len(s)} "
                  "singular values were kept, so many modes fit noise. Set tol just above "
                  f"the noise plateau (the singular values suggest about {level:.1g}), "
                  "give the order, or remove weak modes with select().")
    omega_b, _ = _esprit_poles(w[:, 1:], dt, L, order, tol, variant)
    err = _match_error(omega, omega_b)
    res = _finalize(omega, err, chans, dt, real=real, lo=lo, hi=hi,
                    allow_growing=allow_growing, min_magnitude=min_magnitude, t0=t0,
                    ref_channel=ref_channel % chans.shape[0],
                    info={"method": f"esprit-{variant}", "tol": tol, "L": L, "dt": dt,
                          "order": len(omega), "singular_values": s})
    return _as_result(res, one)


def _compressed_hankel(Y, rows, max_columns=20000):
    """Block Hankel matrix of all samples, compressed by an LQ factorisation.

    The matrix ``H`` has ``rows + 1`` block rows and as many block columns
    as the record allows, with blocks ``Y[i + j]`` of shape ``(n_out, n_in)``.
    Returned is ``L`` of ``H = L Q``. ``Q`` has orthonormal rows, so it
    changes neither the singular values nor the left singular vectors of
    ``H``, and it drops out of the state matrix. The columns are processed in
    chunks to bound the memory.
    """
    N, n_out, n_in = Y.shape
    cols = N - rows
    chunk = max(1, max_columns // n_in)
    R = None
    for start in range(0, cols, chunk):
        j = np.arange(start, min(cols, start + chunk))
        B = Y[np.arange(rows + 1)[:, None] + j[None, :]]    # rows + 1, cols, n_out, n_in
        B = B.transpose(0, 2, 1, 3).reshape((rows + 1) * n_out, len(j) * n_in)
        block = B.conj().T if R is None else np.vstack([R, B.conj().T])
        R = qr(block, mode="r", overwrite_a=True, check_finite=False)[0]
        R = R[:min(R.shape)]
    return R.conj().T


def _era_poles(U, s, Vh, H1, n, dt):
    if n == 0:
        return np.zeros(0, complex), np.zeros((0, 0)), np.zeros((0, 0))
    sq = np.sqrt(s[:n])
    A = (U[:, :n].conj().T @ H1 @ Vh[:n].conj().T) / sq[:, None] / sq[None, :]
    lam = eigvals(A).astype(complex)
    with np.errstate(divide="ignore", invalid="ignore"):
        omega = 1j * np.log(lam) / dt
    return omega[np.isfinite(omega)], A, sq


def era(impulse_response: ArrayLike, dt: float, order: int | None = None, *,
        tol: float = 1e-10, block_rows: int | None = None,
        omega_min: float | None = None, omega_max: float | None = None,
        f_min: float | None = None, f_max: float | None = None,
        allow_growing: bool = False, min_magnitude: float | None = None,
        t0: float = 0.0, ref_channel: int = 0) -> HarmInvResult:
    """Modal identification with the eigensystem realization algorithm.

    The impulse responses ``Y_k`` (Markov parameters, one matrix of outputs
    by inputs per sample) form the block Hankel matrices
    ``H0 = [Y_{i+j}]`` and ``H1 = [Y_{i+j+1}]``, with ``block_rows`` block
    rows and as many block columns as the record allows, so that all samples
    contribute. With the truncated SVD
    ``H0 = U_n S_n V_n^H`` the state matrix of a minimal realisation is
    ``A = S_n^(-1/2) U_n^H H1 V_n S_n^(-1/2)``, whose eigenvalues are the
    poles ``z_k = exp(-1j omega_k dt)``.

    Parameters
    ----------
    impulse_response : array_like
        Shape ``(N,)`` for one output and input, ``(N, n_out)`` for several
        outputs (a free decay measured at several points), or
        ``(N, n_out, n_in)`` for several inputs too.
    dt : float
        Sampling interval.
    order : int, optional
        Model order (state dimension, two per real oscillation). By default
        the number of singular values above ``tol`` times the largest.
    tol : float, optional
        Relative noise level, as in :func:`~pyharminv.harminv`.
    block_rows : int, optional
        Number of block rows of the Hankel matrices; default
        ``min((N - 1) // 2, 150)``. The rows span ``block_rows * dt`` in
        time: for close lines in long, finely sampled records a larger value
        is more accurate, at a cost that grows like its cube.
    omega_min, omega_max, f_min, f_max, allow_growing, min_magnitude, t0, ref_channel
        As for :func:`~pyharminv.harminv`.

    Returns
    -------
    HarmInvResult or MultiHarmInvResult
        One channel per output-input pair (outputs vary fastest), so for a
        single input the mode shapes are the output shapes. ``error`` is the
        distance to the closest pole of a realisation of order ``n + 2``;
        ``info`` holds ``singular_values``, ``order`` and ``n_outputs``,
        ``n_inputs``.
    """
    y = np.asarray(impulse_response)
    one = y.ndim == 1
    if y.ndim == 1:
        Y = y[:, None, None]
    elif y.ndim == 2:
        Y = y[:, :, None]
    elif y.ndim == 3:
        Y = y
    else:
        raise ValueError("impulse_response must have 1, 2 or 3 dimensions")
    N, n_out, n_in = Y.shape
    if N < 8:
        raise ValueError("impulse_response needs at least eight samples")
    real, lo, hi = _prepare(Y, dt, omega_min, omega_max, f_min, f_max)
    chans = Y.transpose(0, 2, 1).reshape(N, n_in * n_out).T.astype(complex)
    if np.any(np.all(chans == 0, axis=1)):
        raise ValueError("an output-input pair is identically zero")
    r = min((N - 1) // 2, 150) if block_rows is None else int(block_rows)
    if not 1 <= r <= (N - 1) // 2:
        raise ValueError("block_rows must be between 1 and (N - 1) // 2")
    H = _compressed_hankel(Y.astype(float if real else complex), r)
    H0, H1 = H[:-n_out], H[n_out:]
    U, s, Vh = svd(H0, full_matrices=False)
    n = _rank(s, order, tol)
    omega, _, _ = _era_poles(U, s, Vh, H1, n, dt)
    omega_b, _, _ = _era_poles(U, s, Vh, H1, min(n + 2, len(s)), dt)
    err = _match_error(omega, omega_b)
    info: dict[str, Any] = {"method": "era", "tol": tol, "dt": dt, "order": n,
                            "block_rows": r, "singular_values": s,
                            "n_outputs": n_out, "n_inputs": n_in}
    res = _finalize(omega, err, chans, dt, real=real, lo=lo, hi=hi,
                    allow_growing=allow_growing, min_magnitude=min_magnitude, t0=t0,
                    ref_channel=ref_channel % chans.shape[0], info=info)
    return _as_result(res, one)
