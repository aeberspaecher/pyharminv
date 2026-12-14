import numpy as np

from pyharminv import datasets, harminv


def test_tuning_fork_loads():
    fork = datasets.tuning_fork()
    assert fork.data.ndim == 1
    assert len(fork.data) == len(fork.t)
    assert round(1 / fork.dt) == 4410
    assert np.isclose(np.abs(fork.data).max(), 1.0)
    assert np.isclose(fork.t[0], 2.0)
    assert fork.license == "CC-BY-SA-4.0"
    assert "Siemens Stiftung" in fork.attribution


def test_tuning_fork_rings_at_440_hz():
    fork = datasets.tuning_fork()
    seg = fork.data[(fork.t > 5) & (fork.t < 7)]
    r = harminv(seg, fork.dt, f_min=400, f_max=480, tol=1e-2)
    main = r[int(np.argmax(r.magnitude))]
    assert abs(main.frequency[0] - 439.7) < 0.2
    assert 2000 < main.Q[0] < 20000
