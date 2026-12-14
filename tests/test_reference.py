"""Comparison with the harminv C program (the reference implementation).

``tests/reference/harminv_c.npz`` holds the results of harminv 1.4 on the
signals of ``tests/reference/cases.py``, written by
``tests/reference/generate.py``. If the program is installed, it is also
run live on the same signals.

For every case, both programs must find the same lines, and pyharminv must
be at least as close to the true parameters as the reference.
"""

import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from pyharminv import harminv

REF = Path(__file__).resolve().parent / "reference"
sys.path.insert(0, str(REF))
from cases import CASES  # noqa: E402
from generate import run_harminv_c  # noqa: E402

STORED = np.load(REF / "harminv_c.npz")
# harminv prints about six significant digits
PRINT_FLOOR = 1e-5


def match(found, true):
    return np.array([np.argmin(np.abs(found - w)) for w in true])


def check_against_reference(name, omega_ref, amp_ref):
    case = CASES[name]
    x = case["signal"]()
    lo, hi = case["band"]
    r = harminv(x, case["dt"], omega_min=lo, omega_max=hi)
    r = r.select(min_magnitude=1e-6)
    true_w, true_d = case["omega"], case["amplitude"]

    # the same lines: one found mode per true line in both results, and
    # the two estimates agree to within a tenth of the line width
    assert len(r) == len(omega_ref) == len(true_w)
    i_py, i_ref = match(r.omega, true_w), match(omega_ref, true_w)
    assert len(set(i_py)) == len(set(i_ref)) == len(true_w)
    width = -2 * true_w.imag
    assert np.all(np.abs(r.omega[i_py] - omega_ref[i_ref]) < 0.1 * width)

    # pyharminv is at least as accurate as the reference
    err_py = np.abs(r.omega[i_py] - true_w)
    err_ref = np.abs(omega_ref[i_ref] - true_w)
    assert np.all(err_py <= np.maximum(err_ref, PRINT_FLOOR * np.abs(true_w)))
    amp_py = np.abs(r.amplitude[i_py] - true_d)
    amp_ref = np.abs(amp_ref[i_ref] - true_d)
    assert np.all(amp_py <= np.maximum(amp_ref, PRINT_FLOOR * np.abs(true_d)))


@pytest.mark.parametrize("name", CASES)
def test_stored_reference(name):
    np.testing.assert_allclose(STORED[f"{name}/signal"], CASES[name]["signal"](),
                               rtol=0, atol=1e-14)
    check_against_reference(name, STORED[f"{name}/omega"],
                            STORED[f"{name}/amplitude"])


@pytest.mark.skipif(shutil.which("harminv") is None,
                    reason="the harminv program is not installed")
@pytest.mark.parametrize("name", CASES)
def test_live_reference(name):
    case = CASES[name]
    omega, amp = run_harminv_c(case["signal"](), case["dt"], *case["band"])
    check_against_reference(name, omega, amp)
