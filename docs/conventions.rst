Conventions across disciplines
==============================

Harmonic inversion is used in NMR spectroscopy, optics and photonics,
structural dynamics and electrical engineering, and each field writes the
same damped oscillation differently. This page maps pyharminv's quantities to
each field's, so that results can be compared with textbooks and other
software without sign errors or factors of two.

pyharminv's convention
----------------------

A complex signal is a sum of modes

.. math::

   c(t) = \sum_k d_k\, e^{-i\omega_k (t - t_0)}, \qquad
   \omega_k = \Omega_k - i\,\Gamma_k / 2 ,

and a real signal is the real part of such a sum, with only the modes with
:math:`\Omega_k \ge 0` reported. All frequencies are **angular** (rad per
unit of time) unless ``frequency_unit="Hz"`` is requested.

.. list-table::
   :header-rows: 1
   :widths: 30 30 40

   * - Quantity
     - pyharminv
     - Meaning
   * - :math:`\Omega = \operatorname{Re}\omega`
     - ``center``
     - angular frequency of the oscillation (damped frequency)
   * - :math:`\Omega / 2\pi`
     - ``frequency``
     - the same in cycles per unit time (Hz for seconds)
   * - :math:`\Gamma = -2 \operatorname{Im}\omega`
     - ``width``
     - full width at half maximum of the power spectrum :math:`|S(\omega)|^2`
       in rad/s; energy decay rate; amplitude decays as :math:`e^{-\Gamma t/2}`
   * - :math:`\Gamma / 2`
     - ``decay_rate``
     - amplitude decay rate
   * - :math:`Q = \Omega / \Gamma`
     - ``Q``
     - quality factor
   * - :math:`|\omega| = \sqrt{\Omega^2 + \Gamma^2/4}`
     - ``natural_frequency``
     - undamped natural angular frequency :math:`\omega_n` of an oscillator
   * - :math:`\zeta = \Gamma / (2|\omega|)`
     - ``damping_ratio``
     - fraction of critical damping
   * - :math:`z = e^{-i\omega\Delta t}`
     - (poles in :func:`~pyharminv.plot.pole_plot` with ``plane="z"``)
     - discrete-time pole; decaying modes lie inside the unit circle

Useful relations: :math:`Q = \sqrt{1 - \zeta^2} / (2\zeta) \approx 1/(2\zeta)`
for weak damping; amplitude decay time :math:`\tau = 2/\Gamma`; energy decay
time (photon lifetime) :math:`1/\Gamma`; logarithmic decrement per period
:math:`\delta = \pi\Gamma/\Omega = \pi/Q`.

Structural dynamics and vibrations
----------------------------------

Modal analysis writes a mode of :math:`M\ddot x + C\dot x + Kx = f` as
:math:`e^{\lambda t}` with the pole

.. math::

   \lambda = -\zeta\omega_n \pm i\,\omega_n\sqrt{1 - \zeta^2} = -\zeta\omega_n \pm i\,\omega_d .

Since :math:`e^{-i\omega t} = e^{\lambda t}`, the mapping is
:math:`\lambda = -i\omega`, that is

.. math::

   \omega_n = |\omega|, \qquad \zeta = -\operatorname{Im}\omega / |\omega|, \qquad
   \omega_d = \operatorname{Re}\omega .

pyharminv reports the pole with positive damped frequency, which is
:math:`\lambda` with negative imaginary part; its conjugate is implied for
real signals. Natural frequencies in Hz are ``natural_frequency / (2 pi)``,
and ``table(frequency_unit="Hz")`` reports frequencies and widths in Hz.

The half-power bandwidth of a mode is :math:`\Delta\omega = 2\zeta\omega_n = \Gamma`.
Mode shapes from :func:`~pyharminv.ssi` are complex, normalised to a largest
component of 1; compare them with :func:`~pyharminv.mac`.

Frequency response functions: pyharminv's spectrum
(:meth:`~pyharminv.HarmInvResult.spectrum`) is
:math:`S(\omega) = \int_{t_0}^\infty c(t)\, e^{i\omega t}\, dt`. Vibration
textbooks usually define the receptance with :math:`e^{+i\Omega t}`
excitation, :math:`H(\Omega) = \int_0^\infty h(t)\, e^{-i\Omega t}\, dt`. For a
real impulse response :math:`h(t)` the two are complex conjugates: the
magnitudes agree, the phases have opposite signs, and so do the imaginary
parts of the anti-resonances returned by
:meth:`~pyharminv.HarmInvResult.zeros`.

Optics, photonics and FDTD
--------------------------

Physics and most electromagnetics codes, including MEEP, use the time
dependence :math:`e^{-i\omega t}`, the same as pyharminv. A resonance has
complex frequency :math:`\omega = \omega_0 - i\gamma` with :math:`\gamma > 0`;
so :math:`\gamma = \Gamma / 2` is the field (amplitude) decay rate,
:math:`\Gamma` the energy decay rate, and

.. math::

   Q = \frac{\omega_0}{\Gamma} = \frac{\operatorname{Re}\omega}{-2\operatorname{Im}\omega},
   \qquad \text{photon lifetime } \tau_\text{ph} = \frac{1}{\Gamma} = \frac{Q}{\omega_0}.

This is the definition MEEP's Harminv output uses, so ``Q`` values compare
directly. MEEP frequencies are in units of :math:`c/a` (cycles, not radians):
divide pyharminv's ``center`` by :math:`2\pi`, or use ``frequency``, when the
time step is in MEEP time units. Linewidths in wavelength follow from
:math:`\Delta\lambda / \lambda = 1/Q`.

Engineers in optics sometimes use :math:`e^{+i\omega t}` (or
:math:`e^{+j\omega t}`). Then a decaying mode has :math:`\operatorname{Im}\omega > 0`;
take the complex conjugate of the signal, or of pyharminv's ``omega``, to
convert.

Electrical engineering and control
----------------------------------

Circuits and control theory use :math:`j = \sqrt{-1}` and the Laplace variable
:math:`s`: a mode is :math:`e^{st}` with :math:`s = \sigma + j\omega_d`,
:math:`\sigma < 0` for stable systems. As in structural dynamics,
:math:`s = -i\omega`:

.. math::

   \sigma = \operatorname{Im}\omega = -\Gamma/2, \qquad
   \omega_d = \mp\operatorname{Re}\omega .

The discrete-time poles of the z-transform, :math:`z = e^{s\Delta t}`, are
exactly pyharminv's :math:`z_k = e^{-i\omega_k\Delta t}`. A second-order
section :math:`\omega_n^2 / (s^2 + 2\zeta\omega_n s + \omega_n^2)` has
``natural_frequency`` :math:`\omega_n` and ``damping_ratio`` :math:`\zeta`;
its quality factor is :math:`Q = 1/(2\zeta)` in the circuit convention, which
differs slightly from pyharminv's :math:`\Omega/\Gamma = \sqrt{1-\zeta^2}/(2\zeta)`
for strongly damped modes.

NMR and spectroscopy
--------------------

A free induction decay is usually written

.. math::

   s(t) = \sum_k A_k\, e^{i\phi_k}\, e^{i\omega_k t}\, e^{-t / T_{2,k}^*},

with :math:`e^{+i\omega t}` for the rotating magnetisation (the sign depends on
the spectrometer and the quadrature detection). With pyharminv:

* feed ``np.conj(fid)`` to get positive frequencies for positive
  :math:`\omega_k`, or keep the data and flip the sign of ``center``;
* :math:`T_2^* = 2/\Gamma = 1/(\Gamma/2)`, the inverse ``decay_rate``;
* the linewidth (FWHM of the absorption line) in Hz is
  :math:`\Delta\nu = 1/(\pi T_2^*) = \Gamma/(2\pi)`, which is the ``width``
  column of ``table(frequency_unit="Hz")``;
* amplitudes and phases are ``magnitude`` and ``phase`` at ``t0``; set
  ``t0`` to the acquisition delay to refer them to the excitation.

Conversion to ppm needs the spectrometer frequency and reference and is
left to NMR packages.

Summary table
-------------

.. list-table::
   :header-rows: 1
   :widths: 22 26 26 26

   * -
     - pyharminv
     - Structural dynamics / EE
     - Photonics (MEEP)
   * - time dependence
     - :math:`e^{-i\omega t}`
     - :math:`e^{\lambda t}`, :math:`e^{st}`
     - :math:`e^{-i\omega t}`
   * - pole
     - :math:`\omega = \Omega - i\Gamma/2`
     - :math:`\lambda = -\zeta\omega_n - i\omega_d = -i\omega`
     - :math:`\omega_0 - i\gamma`
   * - oscillation
     - :math:`\Omega` (``center``)
     - :math:`\omega_d`
     - :math:`\omega_0`
   * - decay
     - :math:`\Gamma` (``width``), energy rate
     - :math:`\zeta\omega_n = \Gamma/2`
     - :math:`\gamma = \Gamma/2`, field rate
   * - quality
     - :math:`Q = \Omega/\Gamma`
     - :math:`1/(2\zeta)` (weak damping)
     - :math:`Q = \omega_0 / (2\gamma)`
