"""Regenerate the reference results of the harminv C program.

Runs Steven G. Johnson's harminv (https://github.com/NanoComp/harminv,
``apt install harminv``) on the test signals defined in ``cases.py`` and
stores signals and results in ``harminv_c.npz``. The program is only called
here, never linked: it is GPL licensed. Usage, from the repository root::

    python tests/reference/generate.py
"""

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cases import CASES  # noqa: E402


def run_harminv_c(signal, dt, omega_min, omega_max, n_basis=None):
    """Modes found by the harminv program, in pyharminv's conventions.

    harminv writes ``a exp(i phi) exp(-i omega t - gamma t)`` per mode; for a
    real input it lists the mirror modes as well, with half the amplitude.
    Returns ``omega = Re - i gamma`` and the complex amplitude, for a real
    signal only the modes with ``Re omega >= 0`` and doubled amplitudes,
    like :func:`pyharminv.harminv`.
    """
    exe = shutil.which("harminv")
    if exe is None:
        raise RuntimeError("the harminv program is not installed")
    real = not np.iscomplexobj(signal)
    if real:
        lines = [f"{v:.17g}" for v in signal]
    else:
        lines = [f"{v.real:.17g}{v.imag:+.17g}i" for v in signal]
    cmd = [exe, "-w", "-t", repr(float(dt))]
    if n_basis is not None:
        cmd += ["-f", str(int(n_basis))]
    cmd += ["--", f"{omega_min:.17g}-{omega_max:.17g}"]
    out = subprocess.run(cmd, input="\n".join(lines) + "\n", capture_output=True,
                         text=True, check=True).stdout
    rows = [r for r in out.splitlines()[1:] if r.strip()]
    data = np.array([[float(v) for v in r.split(",")] for r in rows]).reshape(-1, 6)
    freq, decay, _, amp, phase, _ = data.T
    omega = freq - 1j * decay
    d = amp * np.exp(1j * phase)
    if real:
        keep = freq >= 0
        omega, d = omega[keep], 2 * d[keep]
    order = np.argsort(omega.real)
    return omega[order], d[order]


def main():
    store = {}
    for name, case in CASES.items():
        x = case["signal"]()
        omega, d = run_harminv_c(x, case["dt"], *case["band"])
        store[f"{name}/signal"] = x
        store[f"{name}/omega"] = omega
        store[f"{name}/amplitude"] = d
        print(f"{name}: {len(omega)} modes from harminv")
    np.savez_compressed(HERE / "harminv_c.npz", **store)


if __name__ == "__main__":
    main()
