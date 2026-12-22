import numpy as np
import pytest
from scipy.io import wavfile

from pyharminv.io import UFF58Record, read_signal, read_uff58, read_wav, write_uff58

# a dataset 58 as written by common modal software (pyuff 2.8 layout)
UFF_TEXT = """\
    -1
    58
frf
NONE
NONE
NONE
NONE
{rec6}
         6         3         1  0.00000E+00  5.00000E-01  0.00000E+00
        18    0    0    0 Frequency            Hz
        12    0    0    0 Accel/Force          m/s^2/N
        13    0    0    0 Force                N
         0    0    0    0 NONE                 NONE
{data}
    -1
    -1
    15
         1         0         0        11  0.0000000E+00  0.0000000E+00  0.0000000E+00
    -1
""".format(rec6=f"{4:5d}{0:10d}{0:5d}{0:10d} {'NONE':<10}{3:10d}{2:4d} {'NONE':<10}{1:10d}{3:4d}",
           data="".join(f"{v:20.11E}" for v in [1, 2, 3, -4]) + "\n"
           + "".join(f"{v:20.11E}" for v in [5.5, 0]))


def test_read_uff58_text(tmp_path):
    p = tmp_path / "a.uff"
    p.write_text(UFF_TEXT)
    (r,) = read_uff58(p)
    np.testing.assert_allclose(r.data, [1 + 2j, 3 - 4j, 5.5])
    np.testing.assert_allclose(r.x, [0, 0.5, 1.0])
    assert r.function_type == 4 and r.kind == "frequency response function"
    assert (r.response_node, r.response_direction) == (3, 2)
    assert (r.reference_node, r.reference_direction) == (1, 3)
    assert r.abscissa_label == "Frequency (Hz)" and r.dx == 0.5
    assert r.id_lines[0] == "frf"
    assert "response 3:+2" in repr(r)


@pytest.mark.parametrize("even", [True, False])
@pytest.mark.parametrize("cplx", [True, False])
def test_uff58_round_trip(tmp_path, even, cplx):
    rng = np.random.default_rng(0)
    x = 0.25 * np.arange(11) if even else np.cumsum(rng.uniform(0.1, 1, 11))
    y = rng.standard_normal(11) + (1j * rng.standard_normal(11) if cplx else 0)
    rec = UFF58Record(y, x, 1, response_node=7, response_direction=-3, id_lines=["test"])
    p = tmp_path / "b.unv"
    write_uff58(p, [rec, rec])
    write_uff58(p, [rec], mode="a")
    out = read_uff58(p)
    assert len(out) == 3
    for r in out:
        np.testing.assert_allclose(r.data, y, rtol=1e-10)
        np.testing.assert_allclose(r.x, x, rtol=1e-5)
        assert np.iscomplexobj(r.data) == cplx
        assert (r.response_node, r.response_direction) == (7, -3)
        assert r.is_even == even
    if not even:
        with pytest.raises(ValueError):
            _ = out[0].dx


def test_read_uff58_rejects_binary(tmp_path):
    p = tmp_path / "c.uff"
    p.write_text("    -1\n   58b     1     1         11       100     0     0     0     0\n")
    with pytest.raises(ValueError, match="58b"):
        read_uff58(p)


def test_read_wav(tmp_path):
    x = 0.5 * np.sin(np.arange(1000) / 10)
    wavfile.write(tmp_path / "i16.wav", 8000, (x * 32767).astype(np.int16))
    wavfile.write(tmp_path / "u8.wav", 8000, (x * 127 + 128).astype(np.uint8))
    wavfile.write(tmp_path / "f32.wav", 8000, np.column_stack([x, -x]).astype(np.float32))
    y, dt = read_wav(tmp_path / "i16.wav")
    assert dt == 1 / 8000
    np.testing.assert_allclose(y, x, atol=1e-4)
    y, _ = read_wav(tmp_path / "u8.wav")
    np.testing.assert_allclose(y, x, atol=1.5e-2)
    y, _ = read_wav(tmp_path / "f32.wav")
    assert y.shape == (1000, 2)
    np.testing.assert_allclose(y[:, 1], -x, atol=1e-6)
    raw, _ = read_wav(tmp_path / "i16.wav", normalize=False)
    assert np.abs(raw).max() > 100


def test_read_signal(tmp_path):
    t = 0.01 * np.arange(50)
    x = np.column_stack([np.sin(t), np.cos(t), t])
    np.savetxt(tmp_path / "a.csv", np.column_stack([t, x]), delimiter=",", header="t,a,b,c")
    np.savetxt(tmp_path / "b.txt", x)
    np.save(tmp_path / "c.npy", x)
    with open(tmp_path / "h.csv", "w") as fh:
        fh.write("time;value\n" + "\n".join(f"{a};{b}" for a, b in zip(t, x[:, 0], strict=True)))
    d, dt = read_signal(tmp_path / "a.csv")
    assert dt == pytest.approx(0.01) and d.shape == (50, 3)
    d, dt = read_signal(tmp_path / "a.csv", columns=[1])
    np.testing.assert_allclose(d, x[:, 1])
    d, dt = read_signal(tmp_path / "b.txt", dt=0.5, columns=[0, 2])
    assert dt == 0.5 and d.shape == (50, 2)
    d, _ = read_signal(tmp_path / "c.npy", dt=0.01)
    np.testing.assert_allclose(d, x)
    d, dt = read_signal(tmp_path / "h.csv")
    np.testing.assert_allclose(d, x[:, 0])
    write_uff58(tmp_path / "t.uff", [UFF58Record(x[:, 0], t, 1), UFF58Record(x[:, 1], t, 1),
                                     UFF58Record(x[:, 0] + 0j, t, 4)])
    d, dt = read_signal(tmp_path / "t.uff")
    assert d.shape == (50, 2) and dt == pytest.approx(0.01)
    with pytest.raises(ValueError):
        read_signal(tmp_path / "c.npy")
    with pytest.raises(ValueError):
        read_signal(tmp_path / "b.txt")              # no time column, no dt
    write_uff58(tmp_path / "f.uff", [UFF58Record(x[:, 0] + 0j, t, 4)])
    with pytest.raises(ValueError, match="no time responses"):
        read_signal(tmp_path / "f.uff")


@pytest.mark.parametrize("sep", [";", "\t", "  "])
def test_decimal_comma(tmp_path, sep):
    t = 0.01 * np.arange(200)
    x = np.exp(-t) * np.cos(30 * t)
    rows = [f"{a:.4f}{sep}{b:.6e}".replace(".", ",") for a, b in zip(t, x, strict=True)]
    p = tmp_path / "de.csv"
    for head in ([], [f"Zeit{sep}Weg"]):
        p.write_text("\n".join(head + rows), encoding="utf-8-sig")
        d, dt = read_signal(p)
        assert dt == pytest.approx(0.01)
        np.testing.assert_allclose(d, x, atol=1e-6)
        assert read_signal(p, dt=0.01)[0].shape == (200, 2)


def test_commas_as_separators(tmp_path):
    p = tmp_path / "a.csv"
    for text in ("1,2,3\n4,5,6", "1, 2, 3\n4, 5, 6", "1.0,2.0,3.0\n4.0,5.0,6.0",
                 "1 ,2 ,3\n4 ,5 ,6"):
        p.write_text(text)
        np.testing.assert_array_equal(read_signal(p, dt=1)[0], [[1, 2, 3], [4, 5, 6]])
