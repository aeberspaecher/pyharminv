API reference
=============

.. currentmodule:: pyharminv

Harmonic inversion
------------------

.. autofunction:: harminv

.. autoclass:: HarmInvResult
   :members:

.. autoclass:: HarmInvWarning

.. autoclass:: MultiHarmInvResult
   :members: amplitudes, ref_channel, n_channels, mode_shape, channel, mac,
             reconstruct_all, select, refine, to_dict, from_dict

.. autofunction:: harminv_window

.. autofunction:: fdm_window

ESPRIT and ERA
--------------

.. automodule:: pyharminv.classic
   :no-members:

.. currentmodule:: pyharminv

.. autofunction:: esprit

.. autofunction:: era

Frequency response functions
----------------------------

.. automodule:: pyharminv.frf
   :no-members:

.. currentmodule:: pyharminv

.. autofunction:: frf_modes

.. autofunction:: aaa

.. autofunction:: poles_on_line

.. autoclass:: AAAResult
   :members:

Files
-----

.. automodule:: pyharminv.io
   :no-members:

.. autofunction:: pyharminv.io.read_signal

.. autofunction:: pyharminv.io.read_wav

.. autofunction:: pyharminv.io.read_uff58

.. autofunction:: pyharminv.io.write_uff58

.. autoclass:: pyharminv.io.UFF58Record
   :members:

Mode tracking
-------------

.. automodule:: pyharminv.tracking
   :no-members:

.. currentmodule:: pyharminv

.. autofunction:: track_modes

.. autoclass:: ModeTracks
   :members:

Padé approximation
------------------

.. autofunction:: padeapprox

.. autoclass:: PadeResult
   :members:

.. autofunction:: taylor_coeffs

Preprocessing
-------------

.. automodule:: pyharminv.preprocessing
   :no-members:

.. currentmodule:: pyharminv

.. autofunction:: remove_mean

.. autofunction:: detrend

.. autofunction:: lowpass

.. autofunction:: highpass

.. autofunction:: bandpass

.. autoclass:: FIRFilter
   :members:

Stochastic subspace identification
----------------------------------

.. automodule:: pyharminv.subspace
   :no-members:

.. currentmodule:: pyharminv

.. autofunction:: ssi

.. autofunction:: ssi_cov

.. autofunction:: ssi_data

.. autoclass:: SSIResult
   :members:

.. autofunction:: ssi_stabilization

.. autoclass:: Stabilization
   :members:

.. autofunction:: output_correlation

.. autofunction:: mac

Test signals
------------

.. autofunction:: synthetic_signal

.. autofunction:: lorentzian

.. autofunction:: pyharminv.signals.random_modes

.. autofunction:: random_vibration

Plots
-----

.. automodule:: pyharminv.plot

.. autofunction:: pyharminv.plot.overview

.. autofunction:: pyharminv.plot.spectrum_plot

.. autofunction:: pyharminv.plot.pole_plot

.. autofunction:: pyharminv.plot.singular_value_plot

.. autofunction:: pyharminv.plot.residual_plot

.. autofunction:: pyharminv.plot.mode_shape_plot

Datasets
--------

.. automodule:: pyharminv.datasets
   :no-members:

.. currentmodule:: pyharminv.datasets

.. autofunction:: tuning_fork

.. autoclass:: Dataset
   :members:
