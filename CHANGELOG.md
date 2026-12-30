# Changelog

## Unreleased

Added:

* `poles_on_line`: poles of sampled functions from AAA fits on overlapping
  windows along a line, keeping each window's poles in its middle part. For
  long records with many poles it is much faster than one global fit, and it
  finds zeros of analytic functions (as poles of `1/f`) from samples on or
  below the real axis. Adapted from the resonance search of splitoperator.
* `frf_modes(..., window=...)` uses it for long FRFs: on noise-free data the
  same modes as the global fit, for 120 modes in about a second instead of
  a minute and a half. No gain on noisy data.

Changed defaults and results:

* `remove_mean` and `detrend` work along the first axis by default, the time
  axis of `(N, n_channels)` signals everywhere else in the package. They used
  the last axis, which mixed the channels. One-dimensional signals are not
  affected; pass `axis=-1` for arrays of shape `(n_channels, N)`.
* `era` uses all samples for the poles, not only the first
  `2 * block_rows`; `block_rows` now sets the block rows only.
* `magnitude_std` in `HarmInvResult.table` is the standard deviation of
  `abs(amplitude)`. It was that of the complex amplitude, about 1.4 times
  larger, which stays available as `info["amplitude_std"]`.
* `Stabilization.modes` no longer merges two close modes that are both
  present at the same model orders, which happened with one channel.

Fixed:

* `frf_modes` fits a constant along with the poles (`info["direct"]`).
  Without it the amplitudes were wrong for accelerances and for resonances on
  a background (Fano lines). It warns if poles and constant do not describe
  the FRF and if strong growing modes were discarded, and is about twice as
  fast.
* `esprit` failed with a `LinAlgError` on noisy data with the default `tol`;
  it now limits the rank and warns that `tol` is below the noise level.
* Error bars and cluster statistics in `info` follow a selection of modes;
  after `refine().select()` the table showed those of other modes.
* `FIRFilter.correct` corrects all channels and the amplitude error bars, and
  `FIRFilter.apply` accepts `(N, n_channels)` signals.
* `harminv` with several channels, `esprit` and `era` warn about discarded
  growing modes and look for offsets in every channel.
* `track_modes` links dense modes optimally; the penalty for forbidden links
  used to swamp the distances.
* `SSIResult.to_dict` and `from_dict` keep mode shapes, residues, order and
  reference channel.
* `read_signal` understands decimal commas (`0,01;1,5`).
* Command line: FRFs with different frequency axes are rejected instead of
  mixed, `--min-magnitude` looks at all channels, `--refine` says when it does
  not apply, and file names may contain brackets.
* `overview`, `spectrum_plot`, `residual_plot` and `singular_value_plot`
  accept the signal of a multichannel result.
* `ssi_stabilization` accepts `f_min` and `f_max`.
* Documentation of the default `max_abs` of `HarmInvResult.zeros` and the
  type hint of `padeapprox(residues=...)`.

## 1.0.0 (2026-12-15)

First Python 3 release, a rewrite of the earlier Python 2 `pyharminv`.

* Several channels: `harminv` accepts an array of shape `(N, n_channels)`
  and fits all channels with common poles (stacked filter-diagonalization
  matrices, or a stacked Hankel matrix pencil for `method="pade"`). The
  `MultiHarmInvResult` has per-channel `amplitudes`, `mode_shape`, `mac`,
  `channel(a)` and a joint `refine` (variable projection, channels weighted
  by their noise). New `pyharminv.plot.mode_shape_plot` and notebook 08.
* `esprit` (total or ordinary least squares ESPRIT, one or several channels)
  and `era` (eigensystem realization algorithm for impulse responses with
  several outputs and inputs), returning the same result classes.
* `track_modes` fits overlapping windows of a long record and links the
  modes into `ModeTracks` (frequency, damping ratio, Q and width over time,
  `select(min_coverage)`, `plot`).
* `frf_modes` identifies modes from one or several frequency response
  functions with a rational AAA fit (common poles for several FRFs), and
  `aaa` exposes the AAA algorithm itself.
* `pyharminv.io`: `read_wav`, `read_uff58`/`write_uff58` (universal file
  dataset 58, ASCII, checked against pyuff in both directions) and
  `read_signal` for `.wav`, `.uff`/`.unv`, `.npy` and text tables.
* `pyharminv` command line tool (also `python -m pyharminv`) for batch
  processing of many files with `harminv`, `esprit`, `ssi` or `frf_modes`,
  writing a table, CSV or JSON.
* `HarmInvResult.table` no longer fails after a multichannel `refine`.
* `Stabilization.modes` picks the modes from a stabilization diagram
  automatically (hierarchical clustering of the stable poles by frequency
  and MAC), and `Stabilization.plot(modes=...)` marks them.
* `HarmInvResult.damping_ratio` and `natural_frequency` (previously only on
  `SSIResult`).
* `HarmInvResult.table`, `to_dataframe` and `to_dict`/`from_dict`, with
  frequencies in rad/time or Hz; `harminv` and `ssi` accept the band as
  `f_min`/`f_max` in Hz.
* `refine` reports standard deviations of centre, width and Q
  (`info["center_std"]`, `info["width_std"]`, `info["Q_std"]`) and warns if
  the optimizer does not converge.
* Diagnostic `HarmInvWarning`s: `tol` below the noise level (with a
  suggested value), strong lines near the Nyquist frequency, offsets and
  slow trends, discarded strong growing modes.
* NaN and infinite samples raise a `ValueError`.
* `pyharminv.plot`: `spectrum_plot`, `pole_plot` (complex frequency plane
  or z-plane), `singular_value_plot` (with the `tol` cut) and
  `residual_plot`, and `overview` with all four. New extra `[plot]`.
* Type hints on the public API and a `py.typed` marker; `mypy` runs in CI.
* Validation: tests compare with stored and live results of the harminv C
  program and check that `refine` reaches the Cramér-Rao bound. A weekly
  workflow re-executes all notebooks.
* Course: eight teaching notebooks in `notebooks/course/` (Fourier limit,
  Prony, matrix pencil, Padé and Froissart doublets, filter diagonalization,
  Cramér-Rao bound, anti-resonances, SSI) with exercises and hidden
  solutions, Colab and JupyterLite links; the documentation builds a
  JupyterLite site under `lite/`. New page on conventions across NMR,
  photonics, structural dynamics and electrical engineering.
* `pyharminv.datasets` with `tuning_fork()`, a 12.5 s microphone recording
  of a struck 440 Hz tuning fork (Siemens Stiftung, CC BY-SA 4.0; see
  `datasets/NOTICE.md`). The package licence expression is now
  `BSD-3-Clause AND CC-BY-SA-4.0`.
* Fixed: undamped modes (a pure tone, an offset) whose growth rate came out
  at rounding level were discarded as growing, so `harminv` returned no
  modes for a pure cosine and biased amplitudes for a signal with an offset.
* `harminv` with two solvers: filter diagonalization (default) for long
  signals with many lines, and Padé approximants for short signals.
* Least-squares Padé (matrix pencil) as the default Padé variant; the
  classical robust SVD algorithm is available as `pade_variant="robust"`.
* `HarmInvResult` with Lorentzian parameters, error estimates, `select`,
  `reconstruct`, `spectrum`, `zeros` (anti-resonances) and `refine`
  (nonlinear least squares with error bars).
* `pyharminv.preprocessing`: `remove_mean`, `detrend` (polynomial trends)
  and linear-phase FIR `lowpass`, `highpass` and `bandpass` filters that
  are exact for sums of damped exponentials (no transients) and whose
  effect on the amplitudes is undone by `FIRFilter.correct`.
* Stochastic subspace identification for noise-driven systems
  (output-only modal analysis): `ssi_cov` (covariance-driven) and
  `ssi_data` (data-driven), returning an `SSIResult` (a `HarmInvResult` of
  the output correlation function with mode shapes, damping ratios, PSD
  and MAC), `ssi_stabilization` for stabilization diagrams, and
  `random_vibration` to simulate randomly driven mechanical systems.
* `padeapprox`: Python translation of Chebfun's robust Padé algorithm.
* Synthetic test signals, tests, Sphinx documentation, an example script
  and seven notebooks.
* All options after the data and the sampling interval (and, where they
  are required, the frequency band or model orders) are keyword-only, so
  that later releases can add or reorder options without breaking code.
* Requires Python 3.10 or newer; tested on Linux, macOS and Windows with
  Python 3.10 to 3.13 and with the oldest supported NumPy 1.22 and SciPy 1.8.
* The journal PDFs were removed from `references/`; `references/README.md`
  links them by DOI.
* Fixed the sign convention and residue errors of the Python 2 version.
