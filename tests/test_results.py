"""Result conversion, units, input checks and diagnostic warnings."""

import json

import numpy as np
import pytest

from pyharminv import HarmInvResult, HarmInvWarning, harminv, ssi, synthetic_signal

DT = 0.1
T = DT * np.arange(400)
OMEGA = np.array([3.0 - 0.05j, 7.0 - 0.02j])
AMP = np.array([1.0, 0.8 * np.exp(-1.2j)])


def clean_signal():
    return synthetic_signal(T, OMEGA, AMP, real=True)


def test_damping_ratio_and_natural_frequency():
    r = harminv(clean_signal(), DT)
    np.testing.assert_allclose(r.natural_frequency, np.abs(OMEGA), rtol=1e-9)
    np.testing.assert_allclose(r.damping_ratio, -OMEGA.imag / np.abs(OMEGA), rtol=1e-8)
    # weak damping: Q = 1 / (2 zeta)
    np.testing.assert_allclose(r.Q, 1 / (2 * r.damping_ratio), rtol=1e-3)


@pytest.mark.parametrize("unit, scale", [("angular", 1.0), ("Hz", 1 / (2 * np.pi))])
def test_table_units(unit, scale):
    r = harminv(clean_signal(), DT)
    tab = r.table(unit)
    np.testing.assert_allclose(tab["frequency"], OMEGA.real * scale, rtol=1e-9)
    np.testing.assert_allclose(tab["width"], -2 * OMEGA.imag * scale, rtol=1e-7)
    np.testing.assert_allclose(tab["magnitude"], np.abs(AMP), rtol=1e-8)
    assert "frequency_std" not in tab
    with pytest.raises(ValueError, match="frequency_unit"):
        r.table("rpm")


def test_to_dataframe():
    pd = pytest.importorskip("pandas")
    r = harminv(clean_signal(), DT)
    df = r.to_dataframe("Hz")
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 2
    np.testing.assert_allclose(df["frequency"], OMEGA.real / (2 * np.pi), rtol=1e-9)


def test_dict_round_trip_through_json():
    r = harminv(clean_signal(), DT, t0=1.5)
    r.error[0] = np.nan
    data = json.loads(json.dumps(r.to_dict()))
    assert data["error"][0] is None
    back = HarmInvResult.from_dict(data)
    np.testing.assert_array_equal(back.omega, r.omega)
    np.testing.assert_array_equal(back.amplitude, r.amplitude)
    np.testing.assert_array_equal(back.error, r.error)
    assert back.real and back.t0 == 1.5


def test_band_in_hz():
    x = clean_signal()
    by_omega = harminv(x, DT, omega_min=5, omega_max=10)
    by_hz = harminv(x, DT, f_min=5 / (2 * np.pi), f_max=10 / (2 * np.pi))
    np.testing.assert_allclose(by_hz.omega, by_omega.omega)
    assert len(by_hz) == 1
    with pytest.raises(ValueError, match="either"):
        harminv(x, DT, omega_min=1, f_min=1)


def test_refine_reports_q_uncertainty():
    rng = np.random.default_rng(2)
    noise = 0.05
    Q, Q_std = [], None
    for _ in range(40):
        x = synthetic_signal(T, OMEGA, AMP, real=True, noise=noise, rng=rng)
        fit = harminv(x, DT, tol=0.05).select(min_magnitude=0.3).refine(x, DT)
        tab = fit.table()
        Q.append(tab["Q"])
        Q_std = tab["Q_std"]
        assert set(tab) >= {"frequency_std", "width_std", "magnitude_std"}
    # the error bar of a single fit matches the scatter over repetitions
    scatter = np.std(Q, axis=0)
    np.testing.assert_allclose(Q_std, scatter, rtol=0.4)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_input_is_rejected(bad):
    x = clean_signal()
    x[10] = bad
    with pytest.raises(ValueError, match="NaN or infinite"):
        harminv(x, DT)
    with pytest.raises(ValueError, match="NaN or infinite"):
        ssi(np.stack([x, x], axis=1), DT, order=4)
    r = harminv(clean_signal(), DT)
    with pytest.raises(ValueError, match="NaN or infinite"):
        r.refine(x, DT)


def test_clean_signal_gives_no_warning():
    # warnings are errors in this test suite (see pyproject.toml)
    harminv(clean_signal(), DT)
    harminv(clean_signal(), DT, method="pade")


def test_warns_when_tol_below_noise():
    x = synthetic_signal(T, OMEGA, AMP, real=True, noise=1e-2, rng=1)
    with pytest.warns(HarmInvWarning, match="below the noise level") as rec:
        r = harminv(x, DT, tol=1e-10)
    assert r.info["rank_fraction"] > 0.5
    # the suggested tol is within an order of magnitude of the true level
    rel_noise = 1e-2 / np.sqrt(np.mean(clean_signal() ** 2))
    assert 0.1 < 10 * r.info["noise_floor"] / rel_noise < 10
    assert "suggest" in str(rec[0].message)
    harminv(x, DT, tol=rel_noise)  # no warning


def test_warns_near_nyquist():
    nyq = np.pi / DT
    x = synthetic_signal(T, [0.98 * nyq - 0.01j], [1.0], real=True)
    with pytest.warns(HarmInvWarning, match="Nyquist"):
        harminv(x, DT)


def test_warns_about_offset():
    x = clean_signal() + 0.5
    with pytest.warns(HarmInvWarning, match="offset"):
        harminv(x, DT)


def test_warns_about_growing_modes():
    x = np.exp(0.002 * T) * np.cos(3 * T)
    with pytest.warns(HarmInvWarning, match="growing"):
        r = harminv(x, DT)
    assert len(r.select(min_magnitude=0.1)) == 0
    r = harminv(x, DT, allow_growing=True)
    np.testing.assert_allclose(r.omega, [3 + 0.002j], atol=1e-8)


@pytest.mark.parametrize("method", ["fdm", "pade"])
def test_undamped_tone_and_offset_are_kept(method):
    # rounding can give an undamped mode a tiny positive growth rate; such
    # modes used to be discarded as growing, so a pure cosine gave no modes
    x = np.cos(3 * T + 0.4)
    r = harminv(x, DT, method=method)
    np.testing.assert_allclose(r.omega, [3.0], atol=1e-9)
    np.testing.assert_allclose(r.amplitude, [np.exp(-0.4j)], atol=1e-8)
    assert abs(r.Q[0]) > 1e12  # inf, or huge if Im(omega) is -1e-15
    with pytest.warns(HarmInvWarning, match="offset"):
        r = harminv(clean_signal() + 0.5, DT, method=method)
    np.testing.assert_allclose(r.select(omega_min=1).amplitude, AMP, atol=1e-8)


def test_error_bars_follow_a_selection():
    x = synthetic_signal(T, OMEGA, AMP, real=True, noise=0.01, rng=0)
    fit = harminv(x, DT, tol=0.01).select(min_magnitude=0.3).refine(x, DT)
    full, sub = fit.table(), fit.select(omega_min=5).table()
    assert len(fit) == 2
    for key, column in sub.items():
        np.testing.assert_array_equal(column, full[key][1:], err_msg=key)
    np.testing.assert_array_equal(fit[::-1].info["omega_std"], fit.info["omega_std"][::-1])


def test_magnitude_std_matches_scatter():
    start = harminv(clean_signal(), DT)
    mags = []
    for seed in range(200):
        x = synthetic_signal(T, OMEGA, AMP, real=True, noise=0.02, rng=seed)
        fit = start.refine(x, DT)
        mags.append(fit.magnitude)
    np.testing.assert_allclose(fit.table()["magnitude_std"], np.std(mags, axis=0), rtol=0.2)
