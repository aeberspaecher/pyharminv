import json
import subprocess
import sys

import numpy as np
import pytest
from scipy.io import wavfile

from pyharminv.cli import main
from pyharminv.io import UFF58Record, write_uff58

FS = 8000


def tap(f0, seed):
    rng = np.random.default_rng(seed)
    t = np.arange(FS) / FS
    return (np.exp(-3 * t) * np.sin(2 * np.pi * f0 * t)
            + 0.6 * np.exp(-5 * t) * np.sin(2 * np.pi * 1320 * t)
            + 1e-3 * rng.standard_normal(FS))


@pytest.fixture
def files(tmp_path):
    for i, f0 in enumerate([440.0, 445.0]):
        wavfile.write(tmp_path / f"tap_{i}.wav", FS, (tap(f0, i) * 20000).astype(np.int16))
    f = np.arange(1, 301) * 1.0
    om = 2 * np.pi * np.array([50 - 0.5j, 120 - 1j])
    H = sum(0.5 / (1j * (2 * np.pi * f + o)) + 0.5 / (1j * (2 * np.pi * f - np.conj(o)))
            for o in om)
    write_uff58(tmp_path / "frf.uff", [UFF58Record(H, f, 4), UFF58Record(2 * H, f, 4)])
    t = np.arange(FS) / FS
    np.savetxt(tmp_path / "tap.csv", np.column_stack([t, tap(440.0, 3)]), delimiter=",")
    return tmp_path


def test_batch_csv(files, capsys):
    out = files / "modes.csv"
    rc = main([str(files / "tap_*.wav"), "--f-min", "100", "--f-max", "2000", "--tol", "1e-2",
               "--min-magnitude", "0.05", "--format", "csv", "-o", str(out)])
    assert rc == 0
    lines = out.read_text().splitlines()
    assert lines[0].startswith("file,mode,frequency_Hz,damping_ratio")
    rows = [ln.split(",") for ln in lines[1:]]
    assert len(rows) == 4
    f = np.array([float(r[2]) for r in rows])
    np.testing.assert_allclose(f, [440, 1320, 445, 1320], rtol=1e-5)
    zeta = np.array([float(r[3]) for r in rows])
    np.testing.assert_allclose(zeta, 3 / (2 * np.pi * f[[0, 1, 2, 3]]) * [1, 5 / 3, 1, 5 / 3],
                               rtol=0.02)


def test_frf_json_and_table(files, capsys):
    assert main([str(files / "frf.uff"), "--format", "json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    np.testing.assert_allclose([r["frequency_Hz"] for r in rows], [50, 120], rtol=1e-8)
    np.testing.assert_allclose([r["Q"] for r in rows], [50, 60], rtol=1e-6)
    assert main([str(files / "tap.csv"), "--tol", "1e-2", "--min-magnitude", "0.05",
                 "--refine"]) == 0
    text = capsys.readouterr().out
    assert "tap.csv" in text and "f / Hz" in text and len(text.splitlines()) == 4


@pytest.mark.parametrize("method", ["esprit", "ssi"])
def test_other_methods(files, capsys, method):
    rc = main([str(files / "tap.csv"), "--method", method, "--order", "8", "--f-min", "100",
               "--format", "json", "--max-damping", "0.05"])
    assert rc == 0
    rows = json.loads(capsys.readouterr().out)
    f = [r["frequency_Hz"] for r in rows]
    assert any(abs(v - 440) < 1 for v in f)


def test_errors(files, capsys):
    assert main([str(files / "nothing_*.wav")]) == 2
    assert main([str(files / "missing.wav"), str(files / "tap_0.wav"), "--tol", "1e-2"]) == 1
    captured = capsys.readouterr()
    assert "missing.wav" in captured.err and "tap_0.wav" in captured.out
    assert main([str(files / "tap_0.wav"), "--method", "frf"]) == 1


def test_module_entry_point():
    out = subprocess.run([sys.executable, "-m", "pyharminv", "--version"],
                         capture_output=True, text=True, check=True)
    assert out.stdout.startswith("pyharminv ")


def test_mode_with_a_node_at_the_first_sensor(files, capsys):
    t = np.arange(4000) / 4000
    rng = np.random.default_rng(0)
    a = np.exp(-5 * t) * np.cos(2 * np.pi * 200 * t)
    b = np.exp(-8 * t) * np.cos(2 * np.pi * 350 * t)
    y = np.column_stack([a, 0.5 * a + b]) + 1e-3 * rng.standard_normal((4000, 2))
    np.savetxt(files / "node.csv", np.column_stack([t, y]), delimiter=",")
    assert main([str(files / "node.csv"), "--tol", "1e-2", "--min-magnitude", "0.05",
                 "--format", "json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    np.testing.assert_allclose([r["frequency_Hz"] for r in rows], [200, 350], rtol=1e-4)


def test_frfs_with_different_axes(files, capsys):
    f = np.arange(1, 301) * 1.0

    def H(f):
        return 1 / (50**2 - f**2 + 1j * f)

    p = files / "axes.uff"
    write_uff58(p, [UFF58Record(H(f), f, 4), UFF58Record(H(2 * f), 2 * f, 4)])
    assert main([str(p)]) == 1
    assert "different frequency axes" in capsys.readouterr().err
    assert main([str(p), "--columns", "1", "--format", "json", "--refine"]) == 0
    out = capsys.readouterr()
    rows = json.loads(out.out)
    np.testing.assert_allclose([r["frequency_Hz"] for r in rows], [50], rtol=1e-3)
    assert "--refine does not apply" in out.err


def test_brackets_in_a_file_name(files, capsys):
    (files / "tap_0.wav").rename(files / "tap[0].wav")
    assert main([str(files / "tap[0].wav"), "--tol", "1e-2"]) == 0
    assert "tap[0].wav" in capsys.readouterr().out
