import numpy as np
import pytest

from pyharminv import MultiHarmInvResult, era, esprit, harminv, synthetic_signal

DT = 0.1
T = DT * np.arange(400)
OMEGA = np.array([2.0 - 0.05j, 2.3 - 0.1j, 4.0 - 0.02j])
AMP = np.array([1.0, 0.6 * np.exp(1j), 0.3])


def match(omega, ref=OMEGA):
    return omega[[int(np.argmin(np.abs(omega - w))) for w in ref]]


@pytest.mark.parametrize("real", [True, False])
@pytest.mark.parametrize("method", ["esprit-tls", "esprit-ls", "era"])
def test_clean_signal_is_recovered(real, method):
    x = synthetic_signal(T, OMEGA, AMP, real=real)
    if method == "era":
        r = era(x, DT)
    else:
        r = esprit(x, DT, variant=method.split("-")[1])
    assert len(r) == 3
    np.testing.assert_allclose(r.omega, OMEGA, atol=1e-10)
    np.testing.assert_allclose(r.amplitude, AMP, atol=1e-9)
    assert not isinstance(r, MultiHarmInvResult)


def test_noisy_accuracy_comparable_to_harminv():
    rng = np.random.default_rng(0)
    x = synthetic_signal(T, OMEGA, AMP, real=True)
    errs = {"harminv": [], "esprit": [], "era": []}
    for _ in range(30):
        xn = x + 0.05 * rng.standard_normal(len(x))
        errs["harminv"].append(match(harminv(xn, DT, tol=0.05).omega) - OMEGA)
        errs["esprit"].append(match(esprit(xn, DT, order=6).omega) - OMEGA)
        errs["era"].append(match(era(xn, DT, order=6).omega) - OMEGA)
    rms = {k: np.sqrt(np.mean(np.abs(v) ** 2, axis=0)) for k, v in errs.items()}
    assert np.all(rms["esprit"] < 1.5 * rms["harminv"])
    assert np.all(rms["era"] < 2.0 * rms["harminv"])


def test_esprit_several_channels():
    shapes = np.array([[1.0, 0.5], [0.2, 1.0], [0.7, -0.7]])
    y = np.column_stack([synthetic_signal(T, OMEGA, shapes[:, c], real=True)
                         for c in range(2)])
    r = esprit(y, DT)
    assert isinstance(r, MultiHarmInvResult)
    np.testing.assert_allclose(r.omega, OMEGA, atol=1e-10)
    np.testing.assert_allclose(r.amplitudes, shapes, atol=1e-9)


def test_era_several_inputs_and_outputs():
    # residues r_k[out, in] = phi_k[out] * phi_k[in]: a symmetric structure
    phi = np.array([[1.0, 0.5, 0.2], [0.4, -1.0, 0.6], [0.3, 0.3, -1.0]])
    Y = np.zeros((len(T), 3, 2))
    for o in range(3):
        for i in range(2):
            Y[:, o, i] = synthetic_signal(T, OMEGA, phi[:, o] * phi[:, i], real=True)
    r = era(Y, DT)
    assert isinstance(r, MultiHarmInvResult)
    assert r.info["n_outputs"] == 3 and r.info["n_inputs"] == 2
    np.testing.assert_allclose(r.omega, OMEGA, atol=1e-9)
    # channels: outputs vary fastest, so the first three are input 0
    expected = np.hstack([phi * phi[:, [0]], phi * phi[:, [1]]])
    np.testing.assert_allclose(r.amplitudes, expected, atol=1e-8)


def test_order_and_band():
    x = synthetic_signal(T, OMEGA, AMP, real=True)
    r = esprit(x, DT, order=6, omega_min=3.0)
    np.testing.assert_allclose(r.omega, OMEGA[2:], atol=1e-10)
    r = era(x, DT, f_max=3.0 / (2 * np.pi))
    np.testing.assert_allclose(r.omega, OMEGA[:2], atol=1e-10)
    assert r.info["order"] == 6


def test_invalid_input():
    x = synthetic_signal(T, OMEGA, AMP, real=True)
    with pytest.raises(ValueError):
        esprit(x, DT, variant="svd")
    with pytest.raises(ValueError):
        esprit(x[:5], DT)
    with pytest.raises(ValueError):
        era(x, DT, block_rows=1000)
    with pytest.raises(ValueError):
        era(x, -DT)
    with pytest.raises(ValueError):
        esprit(np.column_stack([x, np.zeros_like(x)]), DT)
