import numpy as np
import pytest

mpl = pytest.importorskip("matplotlib")
mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from pyharminv import harminv, synthetic_signal  # noqa: E402
from pyharminv.plot import (  # noqa: E402
    overview,
    pole_plot,
    residual_plot,
    singular_value_plot,
    spectrum_plot,
)

DT = 0.1
T = DT * np.arange(300)
OMEGA = np.array([3.0 - 0.05j, 7.0 - 0.02j])
AMP = np.array([1.0, 0.8])


@pytest.fixture
def fit():
    x = synthetic_signal(T, OMEGA, AMP, real=True, noise=1e-3, rng=0)
    r = harminv(x, DT, tol=1e-2)
    yield r, x
    plt.close("all")


def test_spectrum_plot(fit):
    r, x = fit
    ax = spectrum_plot(r, x, frequency_unit="Hz")
    data, model = ax.get_lines()[:2]
    f = data.get_xdata()
    assert f.min() >= 0
    assert f.max() == pytest.approx(np.pi / DT / (2 * np.pi), rel=1e-2)
    w = 2 * np.pi * f[::50]
    direct = DT * np.exp(1j * np.outer(w, T)) @ x
    np.testing.assert_allclose(data.get_ydata()[::50], np.abs(direct), rtol=1e-9)
    np.testing.assert_allclose(model.get_ydata()[::50], np.abs(r.spectrum(w)), rtol=1e-12)
    assert ax.get_xlabel() == "frequency / Hz"


@pytest.mark.parametrize("plane", ["omega", "z"])
def test_pole_plot(fit, plane):
    r, _ = fit
    ax = pole_plot(r, plane=plane)
    points = np.concatenate([c.get_offsets() for c in ax.collections])
    n = len(r) * (2 if plane == "z" else 1)
    assert len(points) == n
    if plane == "z":
        assert np.all(np.hypot(*points.T) < 1)  # decaying modes lie inside
    with pytest.raises(ValueError, match="plane"):
        pole_plot(r, plane="s")


def test_singular_value_plot_shows_rank():
    x = synthetic_signal(T, OMEGA, AMP, real=True)
    ax = singular_value_plot(x, 1e-8)
    s = ax.get_lines()[0].get_ydata()
    assert s[0] == 1
    assert np.sum(s > 1e-8) == 4  # two real lines -> rank 4
    assert "rank 4" in ax.texts[0].get_text()
    plt.close("all")


def test_residual_plot_reports_noise(fit):
    r, x = fit
    ax = residual_plot(r, x)
    assert "rms" in ax.get_title(loc="left")
    np.testing.assert_allclose(ax.get_lines()[0].get_ydata(), x - r.reconstruct(T))


def test_overview(fit):
    r, x = fit
    fig = overview(r, x)
    assert len(fig.axes) == 4


def test_dt_required_without_info(fit):
    r, x = fit
    r.info.pop("dt")
    with pytest.raises(ValueError, match="dt"):
        residual_plot(r, x)
    residual_plot(r, x, DT)


def test_mode_shape_plot():
    from pyharminv import harminv
    from pyharminv.plot import mode_shape_plot

    t = 0.25 * np.arange(800)
    shapes = np.array([[0.5, 1.0, 0.5], [1.0, 0.0, -1.0]])
    y = np.column_stack([synthetic_signal(t, [1.0 - 0.01j, 2.0 - 0.02j], shapes[:, c],
                                          real=True) for c in range(3)])
    r = harminv(y, 0.25, omega_min=0.5, omega_max=3)
    fig, ax = plt.subplots()
    mode_shape_plot(r, positions=[0.0, 0.5, 1.0], ax=ax)
    lines = ax.get_lines()[:2]
    np.testing.assert_allclose(lines[0].get_ydata(), [0.5, 1.0, 0.5], atol=1e-6)
    np.testing.assert_allclose(lines[1].get_ydata(), [1.0, 0.0, -1.0], atol=1e-6)
    assert "complexity 0.00" in ax.get_legend().get_texts()[0].get_text()
    plt.close(fig)


def test_overview_several_channels():
    x = synthetic_signal(T, OMEGA, AMP, real=True)
    y = np.column_stack([x, np.cos(5 * T) + x])
    r = harminv(y, DT, ref_channel=1)
    fig = overview(r, y)
    residual = fig.axes[3].get_lines()[0].get_ydata()
    np.testing.assert_allclose(residual, 0, atol=1e-6)
    s = singular_value_plot(y, 1e-8, ax=plt.figure().gca()).get_lines()[0].get_ydata()
    assert np.sum(s > 1e-8) == 6
    with pytest.raises(ValueError, match="shape"):
        residual_plot(r, y[:, :1])
    plt.close("all")
