import numpy as np
import pytest

from pyharminv import (
    AAAResult,
    HarmInvResult,
    HarmInvWarning,
    MultiHarmInvResult,
    aaa,
    frf_modes,
    poles_on_line,
)

OMEGA = np.array([1.0 - 0.01j, 1.5 - 0.02j, 2.3 - 0.05j])
AMP = np.array([1.0, 0.5j, 0.3])          # of h(t) = Re sum a exp(-1j omega t)
W = np.linspace(0.2, 3, 400)


def frf(w, amp=AMP, omega=OMEGA):
    """FRF of the real impulse response, exp(-1j w t) convention."""
    d = amp / 2
    return sum(d[k] / (1j * (w + omega[k])) + np.conj(d[k]) / (1j * (w - np.conj(omega[k])))
               for k in range(len(omega)))


def test_aaa_approximates_and_finds_poles():
    z = np.linspace(-1, 1, 200)
    f = 1 / (z - 0.3j) + 2 / (z + 0.5 - 0.2j)
    r = aaa(z, f)
    assert isinstance(r, AAAResult) and r.degree == 2
    zz = np.linspace(-1, 1, 77)
    ref = (1 / (zz - 0.3j) + 2 / (zz + 0.5 - 0.2j))[:, None]
    np.testing.assert_allclose(r(zz), ref, atol=1e-10)
    np.testing.assert_allclose(r(z[:3]), f[:3, None], atol=1e-12)
    p = np.sort_complex(r.poles())
    np.testing.assert_allclose(p, [-0.5 + 0.2j, 0.3j], atol=1e-10)
    np.testing.assert_allclose(r.residues(p)[:, 0], [2, 1], atol=1e-9)
    # an entire function: no small degree, but an accurate fit
    e = aaa(z, np.exp(z), tol=1e-12)
    assert np.max(np.abs(e(zz)[:, 0] - np.exp(zz))) < 1e-10


def test_aaa_bad_input():
    with pytest.raises(ValueError):
        aaa([0, 0, 1], [1, 2, 3])
    with pytest.raises(ValueError):
        aaa([0, 1, 2], np.ones((2, 2)))
    with pytest.raises(ValueError):
        aaa([0, 1, 2], [1, np.nan, 3])


def test_frf_exact():
    r = frf_modes(frf(W), W)
    assert type(r) is HarmInvResult and r.real
    np.testing.assert_allclose(r.omega, OMEGA, atol=1e-10)
    np.testing.assert_allclose(r.amplitude, AMP, atol=1e-10)
    assert np.all(r.error < 1e-8)
    assert r.info["rms_residual"] < 1e-10
    # the same in Hz
    rh = frf_modes(frf(W), W / (2 * np.pi), frequency_unit="Hz")
    np.testing.assert_allclose(rh.omega, OMEGA, atol=1e-10)
    # band
    rb = frf_modes(frf(W), W, f_min=1.2 / (2 * np.pi))
    np.testing.assert_allclose(rb.omega, OMEGA[1:], atol=1e-10)
    # the physics convention is the complex conjugate for a real response
    rp = frf_modes(np.conj(frf(W)), W, sign=1)
    np.testing.assert_allclose(rp.omega, OMEGA, atol=1e-10)


def test_frf_complex_response():
    d = np.array([0.5, 1j, -0.2])
    for sign in (-1, 1):
        if sign == -1:
            w = -W                           # poles at -omega near the samples
            H = sum(d[k] / (1j * (w + OMEGA[k])) for k in range(3))
        else:
            H = sum(1j * d[k] / (W - OMEGA[k]) for k in range(3))
            w = W
        r = frf_modes(H, w, sign=sign, real=False)
        assert not r.real
        np.testing.assert_allclose(r.omega, OMEGA, atol=1e-10)
        np.testing.assert_allclose(r.amplitude, d, atol=1e-10)


def test_frf_several_channels():
    amp2 = AMP * np.array([1, 2, 3])
    H = np.stack([frf(W), frf(W, amp2)], axis=1)
    r = frf_modes(H, W, ref_channel=1)
    assert isinstance(r, MultiHarmInvResult) and r.n_channels == 2
    np.testing.assert_allclose(r.omega, OMEGA, atol=1e-10)
    np.testing.assert_allclose(r.amplitudes, np.stack([AMP, amp2], 1), atol=1e-9)
    np.testing.assert_allclose(r.amplitude, amp2, atol=1e-9)


def test_frf_noisy():
    rng = np.random.default_rng(0)
    H = frf(W)
    noise = 0.002 * np.abs(H).max()
    errs = []
    for _ in range(5):
        Hn = H + noise * (rng.standard_normal(len(W)) + 1j * rng.standard_normal(len(W)))
        r = frf_modes(Hn, W, tol=2 * noise / np.abs(H).max()).select(min_magnitude=0.1)
        assert len(r) == 3
        errs.append(np.abs(r.omega - OMEGA))
    assert np.max(errs) < 5e-3


def test_frf_warnings_and_errors():
    rng = np.random.default_rng(1)
    Hn = frf(W) + 0.05 * (rng.standard_normal(len(W)) + 1j * rng.standard_normal(len(W)))
    with pytest.warns(HarmInvWarning, match="max_degree"):
        frf_modes(Hn, W, tol=1e-6, max_degree=20)
    with pytest.raises(ValueError):
        frf_modes(frf(W), W, sign=0)
    with pytest.raises(ValueError):
        frf_modes(frf(W), -W)
    with pytest.raises(ValueError):
        frf_modes(frf(W)[:10], W)
    with pytest.raises(ValueError):
        frf_modes(np.stack([frf(W)] * 2, 1), W, ref_channel=2)


def test_frf_with_a_direct_term():
    # accelerance: (1j w)^2 times the receptance, constant for w -> infinity
    wn, zeta, r2 = np.array([2.0, 5.0]), 0.01, np.array([1.0, 0.7])
    w = np.linspace(0.5, 8, 600)
    H = sum(-(w**2) * a / (n * n - w * w + 2j * zeta * n * w)
            for a, n in zip(r2, wn, strict=True))
    r = frf_modes(H, w)
    wd = wn * np.sqrt(1 - zeta**2)
    np.testing.assert_allclose(r.omega, wd - 1j * zeta * wn, atol=1e-9)
    np.testing.assert_allclose(np.abs(r.amplitude), r2 * wn**2 / wd, rtol=1e-8)
    np.testing.assert_allclose(r.info["direct"], [r2.sum()], rtol=1e-8)
    # a Fano line: a resonance on a transparent background
    H = (0.8 + 0.6j) - 0.02j / (w - (5 - 0.02j))
    r = frf_modes(H, w, sign=1, real=False)
    np.testing.assert_allclose(r.omega, [5 - 0.02j], atol=1e-10)
    np.testing.assert_allclose(r.amplitude, [-0.02], atol=1e-10)
    np.testing.assert_allclose(r.info["direct"], [0.8 + 0.6j], atol=1e-10)


def test_frf_warns_when_the_amplitudes_are_unreliable():
    # a stiffness-like FRF grows with frequency; poles and a constant cannot follow
    with pytest.warns(HarmInvWarning, match="amplitudes are not"):
        frf_modes(frf(W) / np.abs(frf(W)).max() + 1j * W, W, tol=1e-10)


def test_frf_warns_about_discarded_growing_lines():
    om = np.array([1.5012 + 1e-4j])
    one = np.array([1.0])
    H = frf(W, one, om)
    with pytest.warns(HarmInvWarning, match="growing"):
        r = frf_modes(H, W)
    assert not len(r)
    np.testing.assert_allclose(frf_modes(H, W, allow_growing=True).omega, om, atol=1e-10)
    # an undamped line is not growing
    r = frf_modes(frf(W, one, om.real), W)
    np.testing.assert_allclose(r.omega, om.real, atol=1e-9)


def many_modes(n, rng):
    om = np.sort(rng.uniform(1, 50, n))
    omega = om - 1j * om / (2 * rng.uniform(50, 300, n))
    amp = rng.normal(size=n) + 1j * rng.normal(size=n)
    return omega, amp


def test_poles_on_line_matches_global_fit():
    rng = np.random.default_rng(3)
    omega, amp = many_modes(30, rng)
    w = np.linspace(0.5, 51, 3000)
    H = frf(w, amp, omega)
    # poles of H at -omega and conj(omega); search the positive ones
    p = poles_on_line(w, H, 6.0)
    expect = np.conj(omega)
    assert len(p) == len(expect)
    assert np.max(np.abs(np.sort_complex(p) - np.sort_complex(expect))) < 1e-8
    # several functions with common poles, and a restricted range
    p2 = poles_on_line(w, np.stack([H, 2 * H + 1], axis=1), 6.0, x_range=(10, 20))
    inside = expect[(expect.real >= 10) & (expect.real < 20)]
    assert np.max(np.abs(np.sort_complex(p2) - np.sort_complex(inside))) < 1e-8


def test_poles_on_line_below_the_axis():
    # zeros of f(z) = prod (z - z_k) found as poles of 1/f on Im z = -0.05
    zk = np.arange(1, 20) + 0.3 - 0.08j
    x = np.linspace(0, 21, 2000) - 0.05j
    f = np.prod(x[:, None] - zk[None, :], axis=1)
    p = poles_on_line(x, 1 / f, 3.0, x_range=(0.5, 20.5))
    assert len(p) == len(zk)
    assert np.max(np.abs(p - zk)) < 1e-8


def test_poles_on_line_bad_input():
    with pytest.raises(ValueError):
        poles_on_line([0, 1, 2], [1, 2, 3], 0.0)
    with pytest.raises(ValueError):
        poles_on_line([0, 1, 2], np.ones((2, 2)), 1.0)
    with pytest.raises(ValueError):
        poles_on_line([0, 1, 2], [1, 2, 3], 1.0, x_range=(2, 1))


def test_frf_window_agrees_with_global_fit():
    rng = np.random.default_rng(4)
    omega, amp = many_modes(25, rng)
    w = np.linspace(0.5, 51, 3000)
    H = frf(w, amp, omega)
    g = frf_modes(H, w)
    r = frf_modes(H, w, window=8.0, tol=1e-11)
    assert len(r) == len(g) == len(omega)
    assert np.max(np.abs(r.omega - omega)) < 1e-8
    assert np.max(np.abs(r.amplitude - amp)) < 1e-6
    assert r.info["window"] == 8.0 and r.info["aaa"] is None
    assert np.all(r.error < 1e-6)
    # in Hz, with several channels
    rh = frf_modes(np.stack([H, 3 * H], axis=1), w / (2 * np.pi), frequency_unit="Hz",
                   window=8.0 / (2 * np.pi), tol=1e-11)
    assert np.max(np.abs(rh.omega - omega)) < 1e-8
    with pytest.raises(ValueError):
        frf_modes(H, w, window=-1.0)
