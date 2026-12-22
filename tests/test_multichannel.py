import json

import numpy as np
import pytest

from pyharminv import HarmInvWarning, harminv, synthetic_signal
from pyharminv.multichannel import MultiHarmInvResult

DT = 0.25
T = DT * np.arange(2000)
OMEGA = np.array([0.5 - 0.004j, 1.5 - 0.01j, 2.3 - 0.02j])
# mode shapes, one row per mode, one column per channel
SHAPES = np.array([[0.4, 0.7, 0.6], [0.8, 0.1, -0.6], [0.4, -0.7, 0.5]])
PHASES = np.array([1.0, 1j, 0.5])


def signals(real=True, noise=0.0, rng=0, shapes=SHAPES):
    y = np.column_stack([synthetic_signal(T, OMEGA, shapes[:, c] * PHASES, real=real)
                         for c in range(shapes.shape[1])])
    if noise:
        g = np.random.default_rng(rng)
        y = y + noise * y.std(axis=0) * g.standard_normal(y.shape)
    return y


def match(r, omega=OMEGA):
    return r[[int(np.argmin(np.abs(r.omega - w))) for w in omega]]


@pytest.mark.parametrize("method", ["fdm", "pade"])
@pytest.mark.parametrize("real", [True, False])
def test_clean_signals_give_exact_modes_and_shapes(method, real):
    y = signals(real=real)
    r = harminv(y, DT, method=method, omega_min=0.1, omega_max=3)
    assert isinstance(r, MultiHarmInvResult)
    assert r.n_channels == 3
    r = match(r)
    np.testing.assert_allclose(r.omega, OMEGA, atol=1e-7)
    expected = SHAPES * PHASES[:, None]
    np.testing.assert_allclose(r.amplitudes, expected, atol=1e-6)
    assert np.all(np.diag(r.mac(SHAPES)) > 1 - 1e-10)
    np.testing.assert_allclose(r.amplitude, expected[:, 0], atol=1e-6)


def test_mode_absent_from_the_reference_channel_is_found():
    shapes = SHAPES.copy()
    shapes[1, 0] = 0.0                     # mode 2 has a node at channel 0
    y = signals(shapes=shapes)
    r = match(harminv(y, DT, omega_min=0.1, omega_max=3))
    np.testing.assert_allclose(r.omega, OMEGA, atol=1e-7)
    assert abs(r.amplitudes[1, 0]) < 1e-6
    single = harminv(y[:, 0], DT, omega_min=0.1, omega_max=3)
    assert np.min(np.abs(single.omega - OMEGA[1])) > 1e-3 or len(single) == 2


def test_joint_refine_beats_every_single_channel():
    err_joint, err_single = [], []
    for seed in range(10):
        y = signals(noise=0.02, rng=seed)
        r = match(harminv(y, DT, tol=2e-2, omega_min=0.1, omega_max=3))
        err_joint.append(match(r.refine(y, DT)).omega - OMEGA)
        err_single.append([match(harminv(y[:, c], DT, tol=2e-2, omega_min=0.1, omega_max=3)
                                 .refine(y[:, c], DT)).omega - OMEGA for c in range(3)])
    rms_joint = np.sqrt(np.mean(np.abs(err_joint) ** 2, axis=0))
    rms_single = np.sqrt(np.mean(np.abs(err_single) ** 2, axis=0))      # (channel, mode)
    assert np.all(rms_joint < rms_single.min(axis=0))


def test_refine_reports_consistent_errors():
    y = signals(noise=0.02, rng=1)
    r = harminv(y, DT, tol=2e-2, omega_min=0.1, omega_max=3).select(min_magnitude=0.1)
    f = r.refine(y, DT)
    assert isinstance(f, MultiHarmInvResult) and f.amplitudes.shape == (3, 3)
    assert np.all(np.abs(f.omega - OMEGA) < 5 * f.error)
    np.testing.assert_allclose(f.info["sigma"], 0.02 * y.std(axis=0), rtol=0.1)


def test_one_channel_matches_the_one_dimensional_fit():
    y = signals(noise=0.01)
    r1 = harminv(y[:, 0], DT, tol=1e-2, omega_min=0.1, omega_max=3)
    r2 = harminv(y[:, :1], DT, tol=1e-2, omega_min=0.1, omega_max=3)
    a, b = match(r1), match(r2)
    np.testing.assert_allclose(a.omega, b.omega, atol=1e-6)
    np.testing.assert_allclose(a.amplitude, b.amplitude, atol=1e-5)


def test_result_methods():
    y = signals()
    r = harminv(y, DT, omega_min=0.1, omega_max=3, ref_channel=2)
    assert r.ref_channel == 2
    np.testing.assert_allclose(r.amplitude, r.amplitudes[:, 2])
    np.testing.assert_allclose(r.reconstruct_all(T), y, atol=1e-8)
    np.testing.assert_allclose(r.reconstruct(T), y[:, 2], atol=1e-8)
    c1 = r.channel(1)
    np.testing.assert_allclose(c1.amplitude, r.amplitudes[:, 1])
    sub = r[:2]
    assert isinstance(sub, MultiHarmInvResult) and sub.amplitudes.shape == (2, 3)
    assert np.allclose(np.max(np.abs(r.mode_shape), axis=1), 1)
    weak = r.select(min_magnitude=0.65)
    assert len(weak) == 2                  # largest |d| per mode: 0.7, 0.8, 0.35
    back = MultiHarmInvResult.from_dict(json.loads(json.dumps(r.to_dict())))
    np.testing.assert_allclose(back.amplitudes, r.amplitudes)
    assert back.ref_channel == 2
    with pytest.raises(ValueError):
        r.refine(y[:, :2], DT)
    assert "3 channels" in repr(r)


def test_invalid_input():
    y = signals()
    with pytest.raises(ValueError):
        harminv(np.column_stack([y[:, 0], np.zeros(len(y))]), DT)
    with pytest.raises(ValueError):
        harminv(y, DT, ref_channel=3)
    with pytest.raises(ValueError):
        harminv(y[None], DT)


def test_warnings_look_at_all_channels():
    clean = signals()
    shifted = clean.copy()
    shifted[:, 1] += 2.0                    # not the reference channel
    with pytest.warns(HarmInvWarning, match="offset"):
        harminv(shifted, DT)
    grow = np.exp(0.002 * T) * np.cos(1.0 * T)
    with pytest.warns(HarmInvWarning, match="growing") as rec:
        harminv(np.column_stack([clean[:, 0], grow]), DT)
    assert rec[0].filename == __file__      # points to the caller


def test_error_bars_follow_a_selection():
    y = signals(noise=0.02, rng=1)
    f = harminv(y, DT, tol=2e-2, omega_min=0.1, omega_max=3).select(min_magnitude=0.1).refine(y, DT)
    sub = f.select(omega_min=1.0)
    assert len(sub) == 2
    np.testing.assert_array_equal(sub.table()["frequency_std"], f.table()["frequency_std"][1:])
