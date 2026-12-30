Usage
=====

Installation
------------

.. code-block:: bash

   # a tagged release (recommended, reproducible)
   pip install "pyharminv @ git+https://github.com/aeberspaecher/pyharminv@v1.0.0"
   # from a clone, with tests, docs and notebook extras
   pip install -e .[test,docs,examples]

Basic use
---------

.. code-block:: python

   import numpy as np
   from pyharminv import harminv

   dt = 0.1
   t = dt * np.arange(300)
   x = (np.exp(-0.05 * t) * np.cos(3.0 * t)
        + 0.8 * np.exp(-0.02 * t) * np.cos(7.0 * t + 1.2))

   result = harminv(x, dt)
   print(result)

:func:`~pyharminv.harminv` returns a :class:`~pyharminv.HarmInvResult`
with the complex frequencies ``omega``, amplitudes ``amplitude`` and error
estimates ``error`` of all modes, sorted by frequency, and derived
quantities:

=====================  =====================================================
``center``             line centres :math:`\Omega_k = \mathrm{Re}\,\omega_k`
``frequency``          :math:`\Omega_k / 2\pi`
``width``              full widths at half maximum
                       :math:`\Gamma_k = -2\,\mathrm{Im}\,\omega_k`
``decay_rate``         amplitude decay rates :math:`\Gamma_k / 2`
``Q``                  quality factors :math:`\Omega_k / \Gamma_k`
``damping_ratio``      :math:`\zeta_k = -\mathrm{Im}\,\omega_k / |\omega_k|`
``natural_frequency``  undamped natural frequencies :math:`|\omega_k|`
``magnitude, phase``   :math:`|d_k|`, :math:`\arg d_k`
``lorentzians()``      centre, FWHM, peak height and area of each line
``reconstruct(t)``     the fitted signal
``spectrum(omega)``    the complex spectrum of the fitted signal
``select(...)``        subset of modes by amplitude, error, width or range
``zeros()``            zeros of the spectrum (anti-resonances)
``table(unit)``        all parameters as columns, in rad/time or Hz
``to_dataframe()``     the same as a pandas DataFrame
``to_dict()``          JSON-ready form; ``HarmInvResult.from_dict`` reads it
=====================  =====================================================

Units and tables
----------------

All frequencies are angular frequencies in units of ``1/dt``. To work in
Hz (cycles per unit time, Hz when ``dt`` is in seconds), give the band as
``f_min``/``f_max`` and ask for tables in Hz:

.. code-block:: python

   result = harminv(x, dt, f_min=10, f_max=500)
   result.to_dataframe("Hz")      # frequency, width, damping_ratio, Q, ...
   json.dump(result.to_dict(), open("modes.json", "w"))

After :meth:`~pyharminv.HarmInvResult.refine`, the table also holds the
standard deviations ``frequency_std``, ``width_std``, ``Q_std`` and
``magnitude_std``, which is what high-Q resonators and damping estimates
usually need.

Plots
-----

:mod:`pyharminv.plot` (needs matplotlib, ``pip install .[plot]``) draws the
four pictures that explain a result: the data spectrum with the fit, the
modes in the complex plane, the singular values with the ``tol`` cut, and
the residual.

.. code-block:: python

   from pyharminv.plot import overview, pole_plot

   overview(result, x)                 # all four in one figure
   pole_plot(result, plane="z")        # poles around the unit circle

Each function also draws into a given ``ax`` and accepts matplotlib style
arguments.

Diagnostic warnings
-------------------

:func:`~pyharminv.harminv` emits a :class:`~pyharminv.HarmInvWarning` when
the result is probably not what was intended:

* ``tol`` is below the noise level, so most basis functions were kept and
  many modes fit noise. The message suggests a value; ``info["noise_floor"]``
  and ``info["rank_fraction"]`` hold the numbers behind it.
* Strong lines lie within 5 % of the Nyquist frequency and may be aliased.
* A real signal contains an offset or a slow trend. Remove it with
  :func:`~pyharminv.remove_mean` or :func:`~pyharminv.highpass`; a polynomial
  :func:`~pyharminv.detrend` also removes part of a decaying signal.
* Strong growing modes were discarded: the signal may be non-stationary or
  ``dt`` wrong.

Signals containing NaN or infinite values are rejected with a
``ValueError``. To silence the warnings, use
``warnings.filterwarnings("ignore", category=pyharminv.HarmInvWarning)``.

Signals can be prepared with :func:`~pyharminv.detrend` and the FIR filters
:func:`~pyharminv.lowpass`, :func:`~pyharminv.highpass` and
:func:`~pyharminv.bandpass`, see `Preprocessing: offsets, trends and
filters`_.

Conventions
-----------

* Time dependence :math:`e^{-i\omega t}`; decaying modes have
  :math:`\mathrm{Im}\,\omega < 0`.
* Complex signals: :math:`c(t) = \sum_k d_k e^{-i\omega_k (t - t_0)}`.
* Real signals: :math:`x(t) = \mathrm{Re} \sum_k d_k e^{-i\omega_k (t-t_0)}`
  with :math:`\mathrm{Re}\,\omega_k \ge 0`. A term is the damped cosine
  :math:`|d_k| e^{-\Gamma_k t/2} \cos(\Omega_k t - \arg d_k)`.
* Amplitudes refer to the first sample, at time ``t0`` (default 0).
* All frequencies are angular frequencies in units of ``1/dt``.

Lorentzian lines
----------------

A damped cosine :math:`A e^{-\Gamma t/2}\cos\Omega t` has the one-sided
Fourier transform
:math:`\int_0^\infty x(t) e^{i\omega t}\,dt`, whose real part near
:math:`\Omega` is the Lorentzian

.. math::

   \frac{A}{\Gamma} \, \frac{1}{1 + \left(\frac{\omega - \Omega}{\Gamma/2}\right)^2} .

:meth:`~pyharminv.HarmInvResult.lorentzians` returns these parameters for
every mode, and :func:`~pyharminv.lorentzian` evaluates them. A complex
amplitude adds a dispersive part to the line, see
:meth:`~pyharminv.HarmInvResult.spectrum`.

Noisy data
----------

Set ``tol`` to the relative noise level of the data, i.e. the standard
deviation of the noise divided by the rms of the signal. Smaller values are
safe but return more spurious weak modes; larger values can lose weak or
broad lines. Spurious modes have small amplitudes and large error estimates
and are removed with :meth:`~pyharminv.HarmInvResult.select`:

.. code-block:: python

   result = harminv(x, dt, tol=rel_noise)
   lines = result.select(min_magnitude=0.05, max_rel_error=1e-3)

Only record as long as the signal is above the noise: a long tail of pure
noise adds no information. The accuracy of a line depends on its signal to
noise ratio; weak broad lines are the hardest.

Long signals and frequency windows
----------------------------------

With the default solver the frequency range (``omega_min`` to ``omega_max``,
by default :math:`[0, \pi/dt]` for real and :math:`[-\pi/dt, \pi/dt]` for
complex signals) is split into windows, each requiring about ``k_max``
basis functions. Set ``n_windows``, ``window_width`` or ``K`` (basis
functions per window) to override this. Lines on window boundaries are found
by both neighbouring windows; the duplicate is removed automatically.

When analysing many signals, run them in parallel processes with a single
BLAS thread each (``OMP_NUM_THREADS=1``, or :mod:`threadpoolctl`): the
windows are small matrices, for which multithreaded BLAS is often several
times slower than one thread.

Padé solver
-----------

``method="pade"`` fits the whole band with a type (K-1, K) Padé
approximant, as in Wiersig and Main. The cost grows like :math:`K^3`, so it
is meant for signals of up to a few hundred samples. Two variants exist:

* ``pade_variant="least-squares"`` (default) finds the poles from the
  Hankel matrix of *all* samples (matrix pencil method) and fits the
  amplitudes by least squares. Under noise it is as accurate as FDM.
* ``pade_variant="robust"`` is the classical approximant to the first 2K
  samples, computed with the robust SVD algorithm of
  :func:`~pyharminv.padeapprox`. It is exact for clean data, but with noise
  it uses only part of the record and its rank decision is fragile, so it
  internally uses ``tol / 100``.

Anti-resonances
---------------

If the signal is the impulse response of a linear system, the spectrum
returned by :meth:`~pyharminv.HarmInvResult.spectrum` is (the complex
conjugate of) its frequency response function, a sum of poles
:math:`r_k / (\omega - \omega_k)`. Besides the resonances (the poles) it
can have sharp dips where neighbouring modes cancel, the anti-resonances.
They are zeros of the rational function and do not appear as modes, but
:meth:`~pyharminv.HarmInvResult.zeros` computes them from the fitted
modes:

.. code-block:: python

   result = harminv(impulse_response, dt)
   z = result.zeros()      # Re(z): positions of the dips, -2 Im(z): widths

For a driving-point response (force and response at the same point) there
is one anti-resonance between each pair of neighbouring resonances, at the
resonances of the system clamped at that point; a transfer response can
have none. Unlike a pole, a zero depends on *all* modes, including those
outside the analysed range or removed by ``select``: keep the modes around
the zeros of interest, or approximate the missing ones near the zeros by a
constant ``residual``. See ``notebooks/04_anti_resonances.ipynb``.

Preprocessing: offsets, trends and filters
------------------------------------------

A constant offset is just a mode at zero frequency and needs no treatment.
A drift, however, is a double pole at zero that a sum of simple exponentials
cannot represent; it biases the fitted lines. Remove it with
:func:`~pyharminv.detrend` (least-squares polynomial, ``order=1`` by
default):

.. code-block:: python

   from pyharminv import detrend, harminv

   result = harminv(detrend(x), dt)

Both :func:`~pyharminv.detrend` and :func:`~pyharminv.remove_mean` work along
the first axis, the time axis of signals of shape ``(N, n_channels)``.

A polynomial fit also absorbs part of lines whose period is comparable to
the record length, so keep the order low. What is left of the drift appears
as a weak mode very close to zero frequency, which
``select(omega_min=...)`` removes.

Strong lines outside the band of interest, or a drift close to slow lines,
are better removed with a filter. The usual recursive (IIR) filters are
unsuited to harmonic inversion: their start-up transient decays with the
filter's own poles, which then show up as additional modes, and zero-phase
filtering adds a transient at the end that looks like a growing mode.
:func:`~pyharminv.lowpass`, :func:`~pyharminv.highpass` and
:func:`~pyharminv.bandpass` return linear-phase FIR filters
(:class:`~pyharminv.FIRFilter`) that only keep the output samples for which
the filter fully overlaps the data. The result is *exactly* a sum of the
same damped exponentials, with frequencies and widths unchanged and
amplitudes multiplied by the frequency response :math:`H(\omega_k)`, which
:meth:`~pyharminv.FIRFilter.correct` divides out again:

.. code-block:: python

   from pyharminv import harminv, highpass

   hp = highpass(dt, omega_c=1.0)         # transition band 0.75 ... 1.25
   y, t0 = hp.apply(x)                    # len(y) == len(x) - len(hp) + 1
   result = hp.correct(harminv(y, dt, t0=t0)).select(omega_min=1.25)

The filter costs ``len(hp) - 1`` samples, half of them at the start where
a decaying signal is strongest. Its length is set by the width of the
transition band (``transition``, by default half the cut-off frequency) and
the stop-band attenuation (``attenuation``, 60 dB by default), roughly
``(attenuation - 8) / (2.285 * transition * dt)``: make the transition as
wide as the spacing of the lines allows. Amplitudes refer to the returned
``t0``, the time of the first output sample. Modes in the stop band are
attenuated, not removed; after ``correct`` they carry large, meaningless
amplitudes, so select the pass band by frequency. The high-pass and
two-sided band-pass filters remove constants and linear trends exactly.
Several channels, shape ``(N, n_channels)``, are filtered together, and
``correct`` treats the amplitudes of all channels.
For complex signals, ``bandpass(..., one_sided=True)`` passes only the given
band and not its mirror image at negative frequencies.

Filtering is not needed just to restrict the analysis to a band:
``omega_min`` and ``omega_max`` of :func:`~pyharminv.harminv` do that
without losing samples.

Refinement
----------

:meth:`HarmInvResult.refine <pyharminv.HarmInvResult.refine>` takes the
modes as a starting point and minimises the squared residual over all
frequencies and amplitudes jointly. For white Gaussian noise this is the
maximum-likelihood estimate; its errors reach the Cramér-Rao bound, and
``info["omega_std"]`` gives matching error bars. Remove spurious modes with
:meth:`~pyharminv.HarmInvResult.select` first::

    fit = harminv(x, dt, tol=0.1 * rel_noise).select(min_magnitude=0.05).refine(x, dt)

A ``tol`` below the noise level keeps more modes, which helps to resolve
close lines; ``select`` then drops the spurious extra modes.
The low-level functions :func:`~pyharminv.harminv_window` and
:func:`~pyharminv.padeapprox` are available for direct use.

Several sensors
---------------

When several sensors record the same free decay, pass them together as an
array of shape ``(N, n_channels)``. The channels are fitted with common
frequencies, and the amplitudes of each channel form the mode shapes::

    r = harminv(y, dt, tol=rel_noise, f_min=5, f_max=200)   # y.shape == (N, 3)
    r.amplitudes            # (K, 3)
    r.mode_shape            # normalised to a largest component of 1
    r.mac(other_shapes)     # modal assurance criterion
    fit = r.select(min_magnitude=0.01).refine(y, dt)   # joint maximum likelihood

The result is a :class:`~pyharminv.MultiHarmInvResult`. Its inherited
methods refer to the channel ``ref_channel`` (default 0), and
``r.channel(a)`` gives the plain result for channel ``a``.
:func:`pyharminv.plot.mode_shape_plot` draws the shapes. Fitting jointly is
more accurate than any single channel and finds modes that have a node at
some sensors (notebook 08).

ESPRIT and ERA
--------------

Two classic subspace methods are available with the same result classes,
for comparison and cross-checks: :func:`~pyharminv.esprit` (total least
squares ESPRIT, one or several channels) and :func:`~pyharminv.era` (the
eigensystem realization algorithm for impulse responses with several
outputs and inputs, shape ``(N, n_out, n_in)``)::

    r_esprit = esprit(x, dt, tol=rel_noise)
    r_era = era(h, dt, order=12)          # h.shape == (N, n_out, n_in)

On the same data their accuracy is close to that of :func:`~pyharminv.harminv`
(for close lines in long, finely sampled records give ``era`` more
``block_rows``); unlike ``harminv`` they solve one global problem, so
they suit records of up to a few thousand samples. ``esprit`` needs a ``tol``
above the noise plateau or an ``order``, and warns if ``tol`` is far too small.

Frequency response functions
----------------------------

When the measurement is an FRF rather than a time signal (shaker tests,
impedance or network analysers, transmission spectra),
:func:`~pyharminv.frf_modes` fits a rational function with the AAA
algorithm and returns its poles as modes, with the amplitudes of the
corresponding impulse response, so the result compares directly with
``harminv``::

    from pyharminv import frf_modes

    r = frf_modes(H, f, frequency_unit="Hz", tol=rel_noise)   # H.shape == (M,)
    r = frf_modes(H, f, frequency_unit="Hz")                  # (M, n_channels): common poles
    r.select(min_magnitude=...)                               # drop weak spurious poles

The default ``sign=-1`` is the engineering and NumPy convention
``H(w) = int h(t) exp(-1j w t) dt``; pass ``sign=+1`` for the physics
convention. For a real impulse response (``real=True``, the default) give
the FRF at non-negative frequencies; it is mirrored before the fit. A
constant is fitted along with the poles (``info["direct"]``), so
accelerances and resonances on a transparent background (Fano lines) are
described correctly. If a warning says that growing modes were discarded, a
line may be too narrow for the frequency spacing and the noise; look at it with
``allow_growing=True``. As
with ``tol`` in ``harminv``, set ``tol`` to the relative noise level
(rms noise over the largest ``abs(H)``). An FRF computed by an FFT of
sampled data is periodic in frequency; fit it well below the Nyquist
frequency. :func:`~pyharminv.aaa` is also available on its own for
rational approximation of any sampled function.

For long FRFs with many modes (more than about a hundred in the band, as
from a finite element model or a broadband transmission spectrum), pass
``window``, a few times the mode spacing in the unit of ``freq``::

    r = frf_modes(H, f, frequency_unit="Hz", window=50.0, tol=1e-10)

The poles then come from AAA fits on overlapping windows
(:func:`~pyharminv.poles_on_line`), each with only the modes near it, and the
residues from one least squares fit to the whole FRF. On noise-free data this
gives the same modes as the global fit, for 120 modes in about a second
instead of a minute and a half; on noisy data it gives no gain, since there
the noise, not the degree, limits the fit. Each window stops at ``tol``, so
lower ``tol`` for noise-free data.

:func:`~pyharminv.poles_on_line` also finds zeros of an analytic function
from samples on a line, as poles of ``1/f``: sample on ``Im z = -shift`` to
reach zeros deeper below the real axis than their spacing, as for the
resonances of open billiards and dielectric cavities.

Following modes over time
-------------------------

When frequencies drift, as in structural health monitoring over seasons,
machine run-ups, or a tuning fork whose pitch glides as it decays,
:func:`~pyharminv.track_modes` fits overlapping windows of a long record
and links the modes of consecutive windows into tracks::

    from pyharminv import datasets, track_modes

    fork = datasets.tuning_fork()
    tracks = track_modes(fork.data, fork.dt, window=1.0, step=0.5,
                         f_min=400, f_max=480, tol=1e-2)
    tracks = tracks.select(min_coverage=0.5)   # drop short-lived noise
    tracks.plot("frequency")                   # or "damping_ratio", "Q", "width"

``tracks.frequency``, ``damping_ratio`` and ``Q`` are arrays of shape
``(n_windows, n_tracks)`` with ``nan`` where a track was not found. A mode
continues its track if its complex frequency moved by less than
``max_jump`` (default a quarter of the Fourier resolution of a window) and
it was missing in at most ``max_gap`` windows. Pass ``fit`` to use another
method per window, for example ``ssi`` for noise-driven data.

Files and the command line
--------------------------

:mod:`pyharminv.io` reads WAV files (:func:`~pyharminv.io.read_wav`) and the
function records of universal files, dataset 58
(:func:`~pyharminv.io.read_uff58`, :func:`~pyharminv.io.write_uff58`), the
exchange format of modal testing software, with node and direction
labels. :func:`~pyharminv.io.read_signal` picks the reader by extension
and also reads ``.npy`` files and text tables (also with decimal commas, if
semicolons, tabs or spaces separate the columns)::

    from pyharminv.io import read_signal, read_uff58

    y, dt = read_signal("run.uff")            # all time responses as columns
    frfs = [r for r in read_uff58("test.uff") if r.function_type == 4]

The ``pyharminv`` command processes many files at once and prints one row
per mode and file (frequency in Hz, damping ratio, Q, width, magnitude,
phase, error), as a table, CSV or JSON:

.. code-block:: sh

   pyharminv tap_*.wav --f-min 100 --f-max 2000 --tol 1e-3 --format csv -o modes.csv
   pyharminv test.uff                       # FRF records: frf_modes
   pyharminv run.uff --method ssi --order 40 --max-damping 0.1
   pyharminv data.csv --dt 1e-3 --columns 0 2 --refine

``--method`` is ``harminv`` (default for time data), ``esprit``, ``ssi`` or
``frf`` (default for universal files with FRF records); ``--min-magnitude``,
``--max-error`` (Hz) and ``--max-damping`` filter the modes. With several
channels a mode is kept if it is strong enough in any of them; magnitude and
phase are those of the first channel. Files that fail
are reported on standard error and the others are still processed; the
exit status is 1 then. ``python -m pyharminv`` works too.

Example
-------

``examples/lorentz_fit.py`` fits twelve lines, two of them closer than the
Fourier resolution, to a noisy sum of damped cosines and produces the figure
on the front page.

Noise-driven systems: stochastic subspace identification
--------------------------------------------------------

Harmonic inversion needs a free decay. If a system can only be measured
while it is driven by an unknown, broadband excitation (wind, traffic,
operation, thermal noise), the response is not a sum of damped exponentials
and :func:`~pyharminv.harminv` fails on it. Stochastic subspace
identification (SSI) identifies the modes from such output-only data. The
theory is explained in :doc:`theory_ssi`.

.. code-block:: python

   from pyharminv import remove_mean, ssi_cov, ssi_data, ssi_stabilization

   y = remove_mean(y)                  # shape (n_samples, n_channels)
   r = ssi_cov(y, dt, order=16, block_rows=40)
   modes = r.select(max_rel_error=0.01, max_damping=0.2)
   print(modes)
   modes.omega, modes.damping_ratio, modes.mode_shape

The signal has time along the first axis and one column per channel; a
one-dimensional array is a single channel. Two variants are available:

* :func:`~pyharminv.ssi_cov` (covariance-driven) estimates the output
  correlations by FFT and realizes a state-space model from them. After the
  FFT its cost does not depend on the record length, so it suits long
  records, many channels and exploring the order.
* :func:`~pyharminv.ssi_data` (data-driven) projects future onto past
  outputs with an LQ factorisation of the data. It is numerically more
  robust and slightly more accurate for short records, at a cost that grows
  linearly with the record length.

:func:`~pyharminv.ssi` selects the variant with ``method="cov"`` or
``method="data"`` (aliases ``"covariance"`` and ``"direct"``).

Results
~~~~~~~

Both return an :class:`~pyharminv.SSIResult`. It is a
:class:`~pyharminv.HarmInvResult` of the **output correlation function**,
which for a system driven by white noise decays like a free response with
the same poles. ``omega``, ``error``, ``center``, ``width``, ``Q``,
``select``, ``spectrum`` and ``reconstruct`` therefore mean what they mean
for harmonic inversion; ``amplitude`` holds the coefficients of the
auto-correlation of the reference channel (``ref_channel``, default 0).
In addition:

==========================  ================================================
``natural_frequency``       :math:`|\omega_k|`, the undamped frequency
``damping_ratio``           :math:`\zeta_k = -\mathrm{Im}\,\omega_k / |\omega_k|`
``mode_shape``              complex mode shapes, shape ``(K, n_channels)``,
                            largest component 1
``residue``                 coefficients of all correlations,
                            shape ``(K, n_channels, n_channels)``
``correlation(tau)``        model correlation matrices for lags ``tau``
``psd(omega, full=False)``  model power spectral density (two-sided, per
                            unit angular frequency); ``2 * psd(2 pi f)``
                            compares with :func:`scipy.signal.welch`
``mac(other=None)``         modal assurance criterion between mode shapes
``select(...)``             as for harmonic inversion, plus bounds
                            ``min_damping``, ``max_damping`` on the
                            damping ratio
``order``, ``info``         model order; singular values, ``A``, ``C``,
                            ``G``, number of block rows
==========================  ================================================

The conventions are those of a real signal in harmonic inversion: only
poles with :math:`\mathrm{Re}\,\omega \ge 0` are listed, and
:math:`R(\tau) = \mathrm{Re} \sum_k M_k e^{-i\omega_k\tau}` for
:math:`\tau \ge \Delta t` with the residue matrices :math:`M_k`. At lag
zero the measured correlation also contains the variance of the measurement
noise, which the model leaves out.

Model order and spurious poles
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The order is the dimension of the state: two per oscillating mode. Choose
it generously, about twice what the expected modes need, and remove the
spurious poles afterwards:

* ``error`` is the distance of each pole to the closest pole at order
  ``order + 2``. Physical poles barely move, noise poles jump; keep poles
  with ``max_rel_error`` of about ``0.01``.
* Noise poles are often strongly damped (``max_damping``); harmonic
  components of the excitation have almost no damping (``min_damping``).
* Poles that hardly contribute to the reference correlation have a small
  ``magnitude`` (``min_magnitude``).

Without ``order``, a heuristic places it after the last large drop of the
singular values (``info["singular_values"]``). The reliable tool is the
stabilization diagram, which identifies the poles for a range of orders
from a single SVD:

.. code-block:: python

   st = ssi_stabilization(y, dt, range(2, 61, 2), block_rows=40)
   st.plot()                                  # needs matplotlib
   order, omega, zeta, stable = st.poles(stable_only=True)

A pole is stable if a pole at the previous order matches its natural
frequency (``freq_tol``, default 1 %), damping ratio (``damping_tol``, 5 %)
and, for several channels, mode shape (``mac_tol``, MAC 0.98). Physical
modes form vertical lines of stable poles.

:meth:`Stabilization.modes <pyharminv.Stabilization.modes>` reads the
diagram automatically, as operational modal analysis software does for
monitoring: it clusters the stable poles by natural frequency and MAC and
keeps the clusters that appear in at least half of the orders. Two poles of
the same order count as different modes, however close they are. It returns
one representative pole per cluster:

.. code-block:: python

   modes = st.modes()                  # SSIResult, one pole per cluster
   modes.info["cluster_size"]          # in how many orders each mode appeared
   modes.info["frequency_std"]         # scatter over the cluster
   st.plot(modes=modes)                # marks the picked modes

Coloured excitation can also give stable poles; with one channel, where
the shape criterion is missing, check weak modes by hand.

Block rows and sampling
~~~~~~~~~~~~~~~~~~~~~~~

``block_rows`` (:math:`i`) sets the longest lag, :math:`(2i-1)\,\Delta t`,
and the largest order, :math:`(i-1)` times the number of channels.
:math:`i\,\Delta t` should cover at least one period of the slowest mode
of interest; 20 to 100 rows are typical. Sample, or decimate, to a few
times the highest frequency of interest: strong oversampling crowds the
poles near :math:`\lambda = 1` and requires many block rows.

Excitation and noise
~~~~~~~~~~~~~~~~~~~~

* Remove the mean and drifts first (:func:`~pyharminv.remove_mean`,
  :func:`~pyharminv.detrend`); an offset is a pole at zero frequency.
* White measurement noise does not bias SSI, since it only enters the
  correlation at lag zero, but it inflates the statistical error; at very
  low signal-to-noise ratios the required record length grows steeply.
  Do not band-pass filter narrowly, which colours the noise.
* A coloured excitation adds poles of its own, usually strongly damped. A
  harmonic component appears as an undamped pole.
* Several channels separate closely spaced modes by their shapes, which a
  single channel cannot.
* The damping ratio of a randomly excited system is known only to a
  statistical error that decreases like :math:`1/\sqrt{T}`. If a free
  decay can be measured, harmonic inversion of it is far more accurate.

Notebooks 05 to 07 illustrate all of this: the method step by step, the
choice between SSI-Cov, SSI-Data and harmonic inversion, and the limits
under extreme measurement noise.
