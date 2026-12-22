from itertools import permutations

import numpy as np
import pytest

from pyharminv import HarmInvResult, ModeTracks, datasets, harminv, track_modes
from pyharminv.tracking import _link


def chirp_and_line(seed=0):
    rng = np.random.default_rng(seed)
    dt = 0.01
    t = dt * np.arange(20000)
    x = np.cos(5 * t + 0.001 * t**2) + 0.5 * np.cos(8.0 * t)
    return x + 0.01 * rng.standard_normal(len(t)), dt


def test_follows_drifting_line():
    x, dt = chirp_and_line()
    tr = track_modes(x, dt, window=20.0, tol=0.02, omega_min=1, omega_max=12,
                     min_magnitude=0.1)
    assert isinstance(tr, ModeTracks)
    assert tr.n_tracks == 2
    np.testing.assert_allclose(tr.coverage, 1.0)
    # instantaneous frequency 5 + 0.002 t at the window centres
    np.testing.assert_allclose(tr.center[:, 0], 5 + 0.002 * tr.t, atol=2e-3)
    np.testing.assert_allclose(tr.center[:, 1], 8.0, atol=5e-3)
    assert tr.omega.shape == tr.amplitude.shape == tr.error.shape == (len(tr.t), 2)
    np.testing.assert_allclose(np.abs(tr.amplitude[:, 1]), 0.5, rtol=0.1)
    assert len(tr.results) == len(tr.t)
    assert "2 tracks" in repr(tr)


def test_gaps_and_selection():
    rng = np.random.default_rng(1)
    dt = 0.01
    t = dt * np.arange(20000)
    chirp = np.cos(5 * t + 0.001 * t**2)
    chirp[9000:11000] = 0.0                       # the drifting line vanishes for 20 s
    x = chirp + 0.5 * np.cos(8.0 * t) + 0.01 * rng.standard_normal(len(t))
    tr = track_modes(x, dt, window=10.0, step=5.0, tol=0.05, omega_min=1, omega_max=12,
                     min_magnitude=0.1, max_jump=0.1, max_gap=6)
    main = tr.select(min_coverage=0.8)
    assert main.n_tracks == 2
    low = main.center[:, 0]
    gap = (main.t > 90) & (main.t < 110)
    assert np.isnan(low[gap]).all() and np.isfinite(low[~gap]).sum() >= 30
    np.testing.assert_allclose(main.center[:, 1], 8.0, atol=0.05)
    # with a short max_gap the drifting line breaks into two tracks
    short = track_modes(x, dt, window=10.0, step=5.0, tol=0.05, omega_min=1, omega_max=12,
                        min_magnitude=0.1, max_jump=0.1, max_gap=2)
    assert short.select(min_coverage=0.3).n_tracks == 3


def test_custom_fit_and_errors():
    x, dt = chirp_and_line()
    calls = []

    def fit(seg, dt_):
        calls.append(len(seg))
        return harminv(seg, dt_, tol=0.02, omega_min=7, omega_max=9, allow_growing=True)

    tr = track_modes(x, dt, window=20.0, fit=fit)
    assert set(calls) == {2000}
    assert tr.n_tracks == 1
    assert isinstance(tr.results[0], HarmInvResult)
    with pytest.raises(ValueError):
        track_modes(x, dt, window=20.0, fit=fit, tol=0.1)
    with pytest.raises(ValueError):
        track_modes(x, dt, window=0.01)
    with pytest.raises(ValueError):
        track_modes(x, dt, window=1e4)
    with pytest.raises(ValueError):
        track_modes(x, dt, window=20.0, step=-1)


def test_tuning_fork_glide():
    fork = datasets.tuning_fork()
    tr = track_modes(fork.data, fork.dt, window=1.0, step=0.5, f_min=400, f_max=480,
                     tol=1e-2).select(min_coverage=0.5)
    assert tr.n_tracks == 1
    f = tr.frequency[:, 0]
    ok = np.isfinite(f) & (tr.t >= 2.0)  # skip the attack
    slope = np.polyfit(tr.t[ok], f[ok], 1)[0]
    assert 0.001 < slope < 0.01          # Hz per second: the pitch rises
    np.testing.assert_allclose(np.nanmean(f), 439.68, atol=0.03)


def test_plot():
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    x, dt = chirp_and_line()
    tr = track_modes(x, dt, window=20.0, tol=0.02, omega_min=1, omega_max=12,
                     min_magnitude=0.1)
    import matplotlib.pyplot as plt

    for q in ("frequency", "damping_ratio", "Q", "width"):
        _, ax = plt.subplots()
        tr.plot(q, ax=ax)
        assert len(ax.lines) == 2
    with pytest.raises(ValueError):
        tr.plot("phase")
    plt.close("all")


def test_links_are_optimal():
    rng = np.random.default_rng(0)
    for _ in range(300):
        n, m = (int(v) for v in rng.integers(2, 5, 2))
        a, b = rng.uniform(0, 3, n) + 0j, rng.uniform(0, 3, m) + 0j
        cost = np.abs(a[:, None] - b[None, :])

        def score(pairs, cost=cost):        # most links first, then the smallest sum
            c = [cost[r, k] for r, k in pairs if cost[r, k] <= 0.6]
            return len(c), -round(sum(c), 9)

        if n <= m:
            every = [list(enumerate(p)) for p in permutations(range(m), n)]
        else:
            every = [[(r, k) for k, r in enumerate(p)] for p in permutations(range(n), m)]
        links = _link(a, b, 0.6)
        assert score([(r, k) for k, r in links.items()]) == max(map(score, every))
    assert _link(np.array([1.0 + 0j]), np.array([1.0 + 0j]), 0.1) == {0: 0}
    assert _link(np.array([1.0 + 0j]), np.array([5.0 + 0j]), 0.1) == {}
