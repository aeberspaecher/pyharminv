"""Reading measurement files: WAV audio and universal file format 58.

* :func:`read_wav` reads a WAV file (via :mod:`scipy.io.wavfile`) into
  floating point samples and the sampling interval.
* :func:`read_uff58` reads the function records (dataset 58, ASCII form)
  of a universal file (``.uff``, ``.unv``), the exchange format of most
  modal testing software: time histories, FRFs, spectra and correlations
  with their node and direction labels. :func:`write_uff58` writes them.
* :func:`read_signal` picks the reader from the file extension, also for
  ``.npy``, ``.csv`` and text files; the command line tool uses it.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

__all__ = ["UFF58Record", "read_signal", "read_uff58", "read_wav", "write_uff58"]

#: Function types of dataset 58 record 6.
FUNCTION_TYPES = {0: "general", 1: "time response", 2: "auto spectrum", 3: "cross spectrum",
                  4: "frequency response function", 5: "transmissibility", 6: "coherence",
                  7: "auto correlation", 8: "cross correlation", 9: "power spectral density",
                  10: "energy spectral density", 11: "probability density function",
                  12: "spectrum", 13: "cumulative frequency distribution",
                  14: "peaks valley", 15: "stress/cycles", 16: "strain/cycles",
                  17: "orbit", 18: "mode indicator function", 19: "force pattern",
                  20: "partial power", 21: "partial coherence", 22: "eigenvalue",
                  23: "eigenvector", 24: "shock response spectrum",
                  25: "finite impulse response filter",
                  26: "multiple coherence", 27: "order function", 28: "phase compensation"}


def read_wav(path: str | os.PathLike, *, normalize: bool = True) -> tuple[np.ndarray, float]:
    """Read a WAV file.

    Parameters
    ----------
    path : path-like
        The file.
    normalize : bool, optional
        Scale integer samples to the range [-1, 1) (default); floating
        point samples are returned as they are.

    Returns
    -------
    data : numpy.ndarray
        Samples as float, shape ``(N,)`` or ``(N, n_channels)``.
    dt : float
        Sampling interval in seconds.
    """
    from scipy.io import wavfile

    rate, data = wavfile.read(path)
    if np.issubdtype(data.dtype, np.integer):
        info = np.iinfo(data.dtype)
        x = data.astype(float)
        if normalize:
            if info.min == 0:                       # unsigned 8 bit
                x = (x - 128) / 128
            else:
                x = x / -float(info.min)
    else:
        x = data.astype(float)
    return x, 1.0 / rate


@dataclass
class UFF58Record:
    """One function record (dataset 58) of a universal file.

    Attributes
    ----------
    data : numpy.ndarray
        Ordinate values, real or complex.
    x : numpy.ndarray
        Abscissa values (time in s, frequency in Hz, ...).
    function_type : int
        See :data:`FUNCTION_TYPES`; 1 is a time response, 4 an FRF.
    id_lines : list of str
        The five free text header lines.
    response_node, response_direction, reference_node, reference_direction : int
        Node numbers and directions (1 to 6 for +X ... +RZ, negative for
        the opposite sign, 0 for scalar).
    response_entity, reference_entity : str
        Entity names.
    load_case, function_id, version : int
    abscissa_label, ordinate_label : str
        Axis labels of records 8 and 9.
    """

    data: np.ndarray
    x: np.ndarray
    function_type: int = 1
    id_lines: list = field(default_factory=lambda: ["NONE"] * 5)
    response_node: int = 1
    response_direction: int = 0
    reference_node: int = 0
    reference_direction: int = 0
    response_entity: str = "NONE"
    reference_entity: str = "NONE"
    load_case: int = 0
    function_id: int = 0
    version: int = 0
    abscissa_label: str = "NONE"
    ordinate_label: str = "NONE"
    abscissa_spec: tuple = (0, 0, 0, 0)
    ordinate_spec: tuple = (0, 0, 0, 0)

    @property
    def is_even(self) -> bool:
        """Whether the abscissa is evenly spaced."""
        d = np.diff(self.x)
        return len(d) == 0 or bool(np.allclose(d, d[0], rtol=1e-6, atol=0))

    @property
    def dx(self) -> float:
        """Abscissa increment (the sampling interval of a time response)."""
        if len(self.x) < 2 or not self.is_even:
            raise ValueError("the abscissa is not evenly spaced")
        return float((self.x[-1] - self.x[0]) / (len(self.x) - 1))

    @property
    def kind(self) -> str:
        """Name of the function type."""
        return FUNCTION_TYPES.get(self.function_type, f"type {self.function_type}")

    def __repr__(self):
        return (f"UFF58Record({self.kind}, {len(self.data)} "
                f"{'complex' if np.iscomplexobj(self.data) else 'real'} values, "
                f"response {self.response_node}:{self.response_direction:+d}, "
                f"reference {self.reference_node}:{self.reference_direction:+d}, "
                f"x {self.x[0]:g}..{self.x[-1]:g})" if len(self.x) else "UFF58Record(empty)")


def _fixed(line: str, width: int) -> list[float]:
    line = line.rstrip("\n").rstrip()
    out = []
    for i in range(0, len(line), width):
        s = line[i:i + width].strip()
        if s:
            out.append(float(s.replace("D", "E").replace("d", "e")))
    return out


def _int_fields(line: str, widths: list[int]) -> list[str]:
    out, i = [], 0
    for w in widths:
        out.append(line[i:i + w])
        i += w
    return out


def _int(s: str) -> int:
    return int(s) if s.strip() else 0


def _parse58(lines: list[str]) -> UFF58Record:
    if len(lines) < 11:
        raise ValueError("dataset 58 is too short")
    ids = [ln.rstrip("\n").rstrip() for ln in lines[:5]]
    r6 = lines[5].rstrip("\n").ljust(80)
    f6 = _int_fields(r6, [5, 10, 5, 10, 1, 10, 10, 4, 1, 10, 10, 4])
    ftype, fid, ver, lcase = _int(f6[0]), _int(f6[1]), _int(f6[2]), _int(f6[3])
    resp_ent, resp_node, resp_dir = f6[5].strip(), _int(f6[6]), _int(f6[7])
    ref_ent, ref_node, ref_dir = f6[9].strip(), _int(f6[10]), _int(f6[11])
    r7 = lines[6].rstrip("\n").ljust(69)
    f7 = _int_fields(r7, [10, 10, 10, 13, 13, 13])
    otype, n, even = _int(f7[0]), _int(f7[1]), _int(f7[2])
    xmin = float(f7[3].replace("D", "E").strip() or 0)
    dx = float(f7[4].replace("D", "E").strip() or 0)

    def axis(line):
        f = _int_fields(line.rstrip("\n").ljust(52), [10, 5, 5, 5, 1, 20, 1, 20])
        spec = tuple(_int(v) for v in f[:4])
        return spec, f[5].strip(), f[7].strip()

    ax_spec, ax_label, ax_unit = axis(lines[7])
    or_spec, or_label, or_unit = axis(lines[8])
    if otype not in (2, 4, 5, 6):
        raise ValueError(f"unsupported ordinate data type {otype}")
    double = otype in (4, 6)
    cplx = otype in (5, 6)
    vals: list[float] = []
    if double and not even:
        # abscissa in E13.5, ordinates in E20.12
        widths = [13, 20, 20] if cplx else [13, 20, 13, 20]
        for ln in lines[11:]:
            pos = 0
            for wdt in widths:
                f = ln[pos:pos + wdt].strip()
                pos += wdt
                if f:
                    vals.append(float(f.replace("D", "E")))
    else:
        width = 20 if double else 13
        for ln in lines[11:]:
            vals += _fixed(ln, width)
    per = (2 if cplx else 1) + (0 if even else 1)
    if len(vals) < per * n:
        raise ValueError(f"dataset 58 holds {len(vals)} values, expected {per * n}")
    v = np.array(vals[:per * n]).reshape(n, per)
    if even:
        x = xmin + dx * np.arange(n)
        y = v[:, 0] + 1j * v[:, 1] if cplx else v[:, 0]
    else:
        x = v[:, 0]
        y = v[:, 1] + 1j * v[:, 2] if cplx else v[:, 1]
    label = f"{ax_label} ({ax_unit})" if ax_unit and ax_unit != "NONE" else ax_label
    olabel = f"{or_label} ({or_unit})" if or_unit and or_unit != "NONE" else or_label
    return UFF58Record(y, x, ftype, ids, resp_node, resp_dir, ref_node, ref_dir, resp_ent,
                       ref_ent, lcase, fid, ver, label, olabel, ax_spec, or_spec)


def read_uff58(path: str | os.PathLike) -> list[UFF58Record]:
    """Read all function records (dataset 58, ASCII) of a universal file.

    Other datasets are skipped. The binary variant 58b is not supported.
    """
    with open(path, encoding="latin-1") as fh:
        lines = fh.readlines()
    records = []
    i = 0
    while i < len(lines):
        if lines[i].strip() == "-1" and i + 1 < len(lines):
            head = lines[i + 1].split()
            j = i + 2
            while j < len(lines) and lines[j].strip() != "-1":
                j += 1
            if head and head[0] == "58":
                records.append(_parse58(lines[i + 2:j]))
            elif head and head[0] == "58b":
                raise ValueError("binary dataset 58b is not supported; export as ASCII")
            i = j + 1
        else:
            i += 1
    return records


def write_uff58(path: str | os.PathLike, records: list[UFF58Record], *,
                mode: str = "w") -> None:
    """Write function records as dataset 58 (ASCII, double precision).

    ``mode="a"`` appends to an existing file.
    """
    out = []
    for r in records:
        y = np.asarray(r.data)
        x = np.asarray(r.x, float)
        cplx = np.iscomplexobj(y)
        even = r.is_even and len(x) > 1
        ids = (list(r.id_lines) + ["NONE"] * 5)[:5]
        out += ["    -1", "    58"] + [(s or "NONE")[:80] for s in ids]
        out.append(f"{r.function_type:5d}{r.function_id:10d}{r.version:5d}{r.load_case:10d} "
                   f"{r.response_entity[:10]:<10}{r.response_node:10d}{r.response_direction:4d} "
                   f"{r.reference_entity[:10]:<10}{r.reference_node:10d}"
                   f"{r.reference_direction:4d}")
        dx = r.dx if even else 0.0
        out.append(f"{6 if cplx else 4:10d}{len(y):10d}{int(even):10d}"
                   f"{x[0] if len(x) else 0:13.5E}{dx:13.5E}{0.0:13.5E}")
        for spec, lab in ((r.abscissa_spec, r.abscissa_label), (r.ordinate_spec, r.ordinate_label),
                          ((0, 0, 0, 0), "NONE"), ((0, 0, 0, 0), "NONE")):
            out.append(f"{spec[0]:10d}{spec[1]:5d}{spec[2]:5d}{spec[3]:5d} "
                       f"{lab[:20]:<20} {'NONE':<20}")
        cols = [y.real, y.imag] if cplx else [y.real]
        if even:
            flat = np.column_stack(cols).ravel()
            for k in range(0, len(flat), 4):
                out.append("".join(f"{v:20.11E}" for v in flat[k:k + 4]))
        else:
            # abscissa in E13.5, ordinates in E20.12
            rows = np.column_stack([x] + cols)
            per_line = 1 if cplx else 2
            for k in range(0, len(rows), per_line):
                out.append("".join(f"{row[0]:13.5E}" + "".join(f"{v:20.12E}" for v in row[1:])
                                   for row in rows[k:k + per_line]))
        out.append("    -1")
    with open(path, mode, encoding="latin-1") as fh:
        fh.write("\n".join(out) + "\n")


_DECIMAL_COMMA = re.compile(r"[+-]?\d+,\d+([eE][+-]?\d+)?")


def _parse_table(rows: list[str]) -> np.ndarray:
    """Numbers of a text table; commas separate columns or are decimal commas.

    Commas are decimal commas if the columns are separated by something else
    (semicolon, tab, space) and every comma sits inside a number.
    """
    split = [ln.replace(";", " ").split() for ln in rows]
    decimal = all(len(tokens) > 1 or "," not in tokens[0]
                  for tokens in split if tokens) and all(
        _DECIMAL_COMMA.fullmatch(v) for tokens in split for v in tokens if "," in v)
    if decimal:
        return np.array([[float(v.replace(",", ".")) for v in tokens] for tokens in split])
    return np.array([[float(v) for v in ln.replace(";", " ").replace(",", " ").split()]
                     for ln in rows])


def read_signal(path: str | os.PathLike, *, dt: float | None = None,
                columns: list[int] | None = None) -> tuple[np.ndarray, float]:
    """Read samples and sampling interval from a file, by its extension.

    * ``.wav``: :func:`read_wav`.
    * ``.uff``, ``.unv``: the time responses (function type 1) of
      :func:`read_uff58`, one column each; all must share the abscissa.
    * ``.npy``: an array; ``dt`` is required.
    * anything else: a text table (comma, semicolon, tab or space
      separated, ``#`` comments). Decimal commas are recognised if the
      columns are separated by something else, as in ``0,01;1,5``. Without
      ``dt`` the first column is the time and must be evenly spaced.

    ``columns`` selects data columns (after the time column, if any).
    Returns ``(data, dt)`` with data of shape ``(N,)`` or ``(N, n_channels)``.
    """
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".wav":
        data, dt_f = read_wav(p)
        dt = dt_f if dt is None else dt
    elif ext in (".uff", ".unv"):
        recs = [r for r in read_uff58(p) if r.function_type in (0, 1)]
        if not recs:
            raise ValueError(f"{p} holds no time responses (dataset 58, function type 1)")
        if any(len(r.x) != len(recs[0].x) or not np.allclose(r.x, recs[0].x) for r in recs):
            raise ValueError("the time responses have different abscissas")
        data = np.column_stack([r.data for r in recs])
        data = data[:, 0] if data.shape[1] == 1 else data
        dt = recs[0].dx if dt is None else dt
    elif ext == ".npy":
        data = np.load(p)
        if dt is None:
            raise ValueError("give dt for .npy files")
    else:
        text = p.read_text(encoding="utf-8-sig", errors="replace")
        rows = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
        try:
            table = _parse_table(rows)
        except ValueError:                              # a header line
            table = _parse_table(rows[1:])
        if table.ndim != 2 or table.size == 0:
            raise ValueError(f"cannot read a numeric table from {p}")
        if dt is None:
            if table.shape[1] < 2:
                raise ValueError("give dt, or a first column with the time")
            t = table[:, 0]
            d = np.diff(t)
            if not np.allclose(d, d[0], rtol=1e-6):
                raise ValueError("the time column is not evenly spaced")
            dt = float((t[-1] - t[0]) / (len(t) - 1))
            table = table[:, 1:]
        data = table[:, 0] if table.shape[1] == 1 else table
    data = np.asarray(data)
    if columns is not None:
        data2 = data.reshape(len(data), -1)[:, columns]
        data = data2[:, 0] if data2.shape[1] == 1 else data2
    return data, float(dt)
