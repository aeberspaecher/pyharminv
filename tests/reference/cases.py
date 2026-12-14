"""Test signals shared by the reference comparison and its generator.

Each case gives a function returning the signal, the sampling interval,
the frequency band passed to both programs (angular frequencies) and the
true modes.

Only clean signals are compared: the harminv program prints about six
significant digits, and its defaults (one window over the whole band, 100
basis functions, filters on Q and error) suit a moderate number of lines.
"""

import numpy as np

from pyharminv import synthetic_signal


def _case(omega, amp, dt, n, real=True, band=None):
    omega = np.asarray(omega, complex)
    amp = np.asarray(amp, complex)
    t = dt * np.arange(n)

    def signal():
        return synthetic_signal(t, omega, amp, real=real)

    if band is None:
        band = (0.0 if real else -np.pi / dt, np.pi / dt)
    return dict(signal=signal, omega=omega, amplitude=amp, dt=dt, band=band,
                real=real)


CASES = {
    # two well separated damped cosines
    "two_lines": _case([3 - 0.05j, 7 - 0.02j], [1, 0.8 * np.exp(-1.2j)], 0.1, 400),
    # complex signal with negative and positive frequencies
    "complex": _case([-5 - 0.03j, 3 - 0.05j, 9 - 0.1j], [0.7, np.exp(0.5j), 0.3j],
                     0.1, 400, real=False),
    # two lines closer than the Fourier resolution 2 pi / T = 0.21
    "close_pair": _case([5 - 0.02j, 5.08 - 0.03j], [1, 0.6], 0.1, 300),
    # six lines of very different strength and width
    "six_lines": _case([1.2 - 0.01j, 2.0 - 0.1j, 3.1 - 0.005j, 4.4 - 0.03j, 6.0 - 0.2j,
                        8.5 - 0.02j],
                       [1, 0.5j, 0.05, 0.8 * np.exp(2j), 1.5, 0.2], 0.1, 1500),
    # high-Q resonances as in photonics ring-downs (Q = 1e5 and 2e5)
    "high_q": _case([2 - 1e-5j, 2.3 - 5.75e-6j], [1, 0.5], 0.25, 4000),
}
