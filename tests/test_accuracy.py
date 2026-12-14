"""Statistical accuracy: the Cramér-Rao bound.

For white Gaussian noise the Cramér-Rao bound (CRB) is the smallest
standard deviation any unbiased estimator can reach. ``refine`` is the
maximum-likelihood estimator and must reach it; harmonic inversion alone
must stay within a small factor. These tests guard against changes that
quietly degrade accuracy.
"""

import numpy as np
import pytest

from pyharminv import harminv, synthetic_signal

DT = 0.1
T = DT * np.arange(400)
SIGMA = 0.05
N_RUNS = 100


def crb(omega, amp, real):
    """CRB standard deviations of Re and Im of each frequency.

    The parameters are Re and Im of each frequency and amplitude; for a real
    signal the model is ``Re sum d exp(-i w t)``, so the Jacobian is real.
    """
    E = np.exp(-1j * np.outer(T, omega))
    dE = E * amp
    cols = [-1j * T[:, None] * dE, T[:, None] * dE, E, 1j * E]
    J = np.hstack(cols)
    J = J.real if real else np.vstack([J.real, J.imag])
    cov = SIGMA ** 2 * np.linalg.inv(J.T @ J)
    var = np.diag(cov)
    K = len(omega)
    return np.sqrt(var[:K]), np.sqrt(var[K:2 * K])


@pytest.mark.parametrize("omega, amp", [
    # one line
    ([3.0 - 0.05j], [1.0]),
    # two lines closer than the Fourier resolution 2 pi / T = 0.16
    ([5.0 - 0.05j, 5.12 - 0.08j], [1.0, 0.7 * np.exp(1j)]),
])
def test_refine_reaches_cramer_rao_bound(omega, amp):
    omega, amp = np.array(omega), np.array(amp)
    bound_re, bound_im = crb(omega, amp, real=True)

    rng = np.random.default_rng(0)
    rel_noise = SIGMA / np.sqrt(np.mean(synthetic_signal(T, omega, amp, real=True) ** 2))
    est_hi, est_ref = [], []
    for _ in range(N_RUNS):
        x = synthetic_signal(T, omega, amp, real=True, noise=SIGMA, rng=rng)
        r = harminv(x, DT, tol=0.1 * rel_noise)
        # the mode closest to each true line (spurious ones are dropped)
        r = r[[int(np.argmin(np.abs(r.omega - w))) for w in omega]]
        est_hi.append(r.omega)
        fit = r.refine(x, DT)
        est_ref.append(fit.omega[[int(np.argmin(np.abs(fit.omega - w))) for w in omega]])
    est_hi, est_ref = np.array(est_hi), np.array(est_ref)

    std_re = est_ref.real.std(axis=0)
    std_im = est_ref.imag.std(axis=0)
    # 100 runs estimate a standard deviation to about 7 %
    np.testing.assert_allclose(std_re / bound_re, 1, atol=0.3)
    np.testing.assert_allclose(std_im / bound_im, 1, atol=0.3)
    # unbiased within the statistical error
    bias = np.abs(est_ref.mean(axis=0) - omega)
    assert np.all(bias < 4 * np.hypot(bound_re, bound_im) / np.sqrt(N_RUNS))
    # harmonic inversion alone stays within a factor of three
    rms_hi = np.sqrt(np.mean(np.abs(est_hi - omega) ** 2, axis=0))
    assert np.all(rms_hi < 3 * np.hypot(bound_re, bound_im))
