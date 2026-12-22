"""Command line tool: ``pyharminv FILE [FILE ...] [options]``.

Fits every file and prints one row per mode, as a table, CSV or JSON, so
that many measurements can be processed in one call (batch processing)::

    pyharminv tap_*.wav --f-min 100 --f-max 2000 --tol 1e-3 --format csv -o modes.csv
    pyharminv run.uff --method ssi --order 40 --max-damping 0.1
    pyharminv frf.uff                      # FRF records: rational (AAA) fit
    pyharminv data.csv --dt 1e-3 --columns 0 2 --refine

Run ``pyharminv --help`` for all options.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__
from .classic import esprit
from .core import HarmInvResult, harminv
from .frf import frf_modes
from .io import read_signal, read_uff58
from .multichannel import MultiHarmInvResult
from .subspace import SSIResult, ssi

__all__ = ["main"]

COLUMNS = ["file", "mode", "frequency_Hz", "damping_ratio", "Q", "width_Hz", "magnitude",
           "phase", "error_Hz"]


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="pyharminv",
        description="Find the modes (frequencies, damping, amplitudes) of measured signals "
                    "by harmonic inversion and related methods. Reads .wav, .uff/.unv "
                    "(dataset 58), .npy and text tables.")
    p.add_argument("files", nargs="+", help="input files; glob patterns are expanded")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("--method", choices=["auto", "harminv", "esprit", "ssi", "frf"],
                   default="auto",
                   help="identification method; auto: frf for FRF records in universal "
                        "files, harminv otherwise (default)")
    p.add_argument("--dt", type=float, help="sampling interval in s (if the file has none)")
    p.add_argument("--columns", type=int, nargs="+", metavar="N",
                   help="data columns (channels) to use, counted from 0")
    p.add_argument("--f-min", type=float, help="lowest frequency in Hz")
    p.add_argument("--f-max", type=float, help="highest frequency in Hz")
    p.add_argument("--tol", type=float, help="relative noise level (harminv, esprit, frf)")
    p.add_argument("--order", type=int, help="model order (ssi, esprit)")
    p.add_argument("--min-magnitude", type=float, default=0.0,
                   help="drop modes whose amplitude is smaller in every channel (the "
                        "output lists magnitude and phase in the first channel)")
    p.add_argument("--max-error", type=float, default=np.inf,
                   help="drop modes with a larger error estimate (Hz)")
    p.add_argument("--max-damping", type=float, default=np.inf,
                   help="drop modes with a larger damping ratio")
    p.add_argument("--refine", action="store_true",
                   help="polish the modes by nonlinear least squares (harminv, esprit)")
    p.add_argument("--format", choices=["table", "csv", "json"], default="table",
                   help="output format (default: table)")
    p.add_argument("-o", "--output", help="write to this file instead of standard output")
    return p


def _expand(patterns: list[str]) -> list[str]:
    files: list[str] = []
    for pat in patterns:
        pattern = any(c in pat for c in "*?[") and not Path(pat).exists()
        hits = sorted(glob.glob(pat)) if pattern else [pat]
        if not hits:
            raise FileNotFoundError(f"no file matches {pat!r}")
        files += hits
    return files


def _note_refine(path: str, args: argparse.Namespace, method: str) -> None:
    if args.refine:
        print(f"pyharminv: {path}: --refine does not apply to {method} and is ignored",
              file=sys.stderr)


def _peak_magnitude(r: HarmInvResult) -> np.ndarray:
    """Largest amplitude of each mode over the channels."""
    if isinstance(r, MultiHarmInvResult):
        return np.max(np.abs(r.amplitudes), axis=1, initial=0.0)
    if isinstance(r, SSIResult):
        return np.max(np.abs(np.einsum("kaa->ka", r.residue)), axis=1, initial=0.0)
    return np.abs(r.amplitude)


def _fit_file(path: str, args: argparse.Namespace) -> HarmInvResult:
    ext = Path(path).suffix.lower()
    band: dict[str, Any] = {"f_min": args.f_min, "f_max": args.f_max}
    method = args.method
    if ext in (".uff", ".unv") and method in ("auto", "frf"):
        frfs = [r for r in read_uff58(path) if r.function_type == 4]
        if args.columns is not None:
            frfs = [frfs[c] for c in args.columns] if frfs else frfs
        if frfs:
            x = frfs[0].x
            if any(len(r.x) != len(x) or not np.allclose(r.x, x) for r in frfs):
                raise ValueError("the FRFs have different frequency axes; select those "
                                 "with a common axis with --columns")
            H = np.column_stack([r.data for r in frfs])
            H = H[:, 0] if H.shape[1] == 1 else H
            kw = {} if args.tol is None else {"tol": args.tol}
            _note_refine(path, args, "frf")
            return frf_modes(H, x, frequency_unit="Hz", **band, **kw)
        if method == "frf":
            raise ValueError("no FRF records (dataset 58, function type 4) in the file")
    if method == "frf":
        raise ValueError("--method frf needs a universal file with FRF records")
    data, dt = read_signal(path, dt=args.dt, columns=args.columns)
    if method in ("auto", "harminv"):
        kw = {} if args.tol is None else {"tol": args.tol}
        r = harminv(data, dt, **band, **kw)
    elif method == "esprit":
        kw = {} if args.tol is None else {"tol": args.tol}
        r = esprit(data, dt, args.order, **band, **kw)
    else:
        _note_refine(path, args, "ssi")
        r = ssi(data, dt, args.order, **band)
    if args.refine and method != "ssi" and len(r):
        r = r.refine(data, dt)
    return r


def _rows(path: str, r: HarmInvResult, args: argparse.Namespace) -> list[dict[str, Any]]:
    keep = ((_peak_magnitude(r) >= args.min_magnitude)
            & ~(r.error / (2 * np.pi) > args.max_error)
            & ~(r.damping_ratio > args.max_damping))
    tab = r.table("Hz")
    rows: list[dict[str, Any]] = []
    for k in np.flatnonzero(keep):
        rows.append({"file": path, "mode": len(rows),
                     "frequency_Hz": float(tab["frequency"][k]),
                     "damping_ratio": float(tab["damping_ratio"][k]),
                     "Q": float(tab["Q"][k]), "width_Hz": float(tab["width"][k]),
                     "magnitude": float(tab["magnitude"][k]),
                     "phase": float(tab["phase"][k]), "error_Hz": float(tab["error"][k])})
    return rows


def _format(rows: list[dict[str, Any]], fmt: str) -> str:
    if fmt == "json":
        clean = [{k: (None if isinstance(v, float) and not np.isfinite(v) else v)
                  for k, v in row.items()} for row in rows]
        return json.dumps(clean, indent=1) + "\n"
    if fmt == "csv":
        lines = [",".join(COLUMNS)]
        for row in rows:
            f = str(row["file"])
            f = '"' + f.replace('"', '""') + '"' if any(c in f for c in ',"\n') else f
            lines.append(",".join([f, str(row["mode"])]
                                  + [f"{row[c]:.10g}" for c in COLUMNS[2:]]))
        return "\n".join(lines) + "\n"
    out = []
    last = None
    for row in rows:
        if row["file"] != last:
            last = row["file"]
            out.append(f"{last}")
            out.append(f"  {'mode':>4} {'f / Hz':>14} {'zeta':>10} {'Q':>10} "
                       f"{'|d|':>11} {'phase':>8} {'error / Hz':>11}")
        out.append(f"  {row['mode']:4d} {row['frequency_Hz']:14.7g} {row['damping_ratio']:10.4g} "
                   f"{row['Q']:10.4g} {row['magnitude']:11.4g} {row['phase']:8.4f} "
                   f"{row['error_Hz']:11.2g}")
    return "\n".join(out) + ("\n" if out else "")


def main(argv: list[str] | None = None) -> int:
    """Run the command line tool; returns the exit status."""
    args = _parser().parse_args(argv)
    try:
        files = _expand(args.files)
    except FileNotFoundError as exc:
        print(f"pyharminv: {exc}", file=sys.stderr)
        return 2
    rows: list[dict[str, Any]] = []
    failed = 0
    for path in files:
        try:
            r = _fit_file(path, args)
        except Exception as exc:  # noqa: BLE001 - report and go on with the batch
            print(f"pyharminv: {path}: {exc}", file=sys.stderr)
            failed += 1
            continue
        rows += _rows(path, r, args)
    text = _format(rows, args.format)
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 1 if failed else 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
