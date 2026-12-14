Course: beyond the Fourier limit
================================

Eight units that build harmonic inversion from the ground up: from the
resolution limit of the Fourier transform, through Prony's method, the
matrix pencil, Padé approximants and filter diagonalization, to noise and
the Cramér–Rao bound, anti-resonances, and the identification of
noise-driven systems. Each unit is one notebook of 45 to 90 minutes with
stated goals and prerequisites, and ends with exercises whose solutions are
hidden until you open them.

The course assumes a first course in signals (the discrete Fourier
transform), linear algebra up to the singular value decomposition, and for
units 7 and 8 some vibrations. It implements the key algorithms from
scratch in a few lines of NumPy before using the library, so that the
library is never a black box.

Running the notebooks
---------------------

Every unit has two buttons at the top:

* **Open in Colab** runs the notebook on Google Colab; the first cell
  installs pyharminv. A Google account is needed.
* **JupyterLite** runs it entirely in your browser, with nothing to
  install and no account. The first start downloads the Python runtime
  and NumPy, SciPy and Matplotlib, so it takes a minute. Changes stay in your browser's
  storage.

To run them locally, get the ``.ipynb`` files from the `course folder on
GitHub <https://github.com/aeberspaecher/pyharminv/tree/main/notebooks/course>`_
and install the extras with ``pip install -e .[examples]``.

Units
-----

.. list-table::
   :header-rows: 1
   :widths: 5 35 10 50

   * - Unit
     - Topic
     - Time
     - Goes deeper
   * - 1
     - :doc:`notebooks/course/unit1_fourier_limit`
     - 45 min
     - :doc:`notebooks/01_harmonic_inversion_basics`
   * - 2
     - :doc:`notebooks/course/unit2_prony`
     - 60 min
     -
   * - 3
     - :doc:`notebooks/course/unit3_matrix_pencil`
     - 60 min
     - :doc:`notebooks/02_noise_and_long_signals`, section 1
   * - 4
     - :doc:`notebooks/course/unit4_pade`
     - 60 min
     - :doc:`notebooks/03_pade_approximation`
   * - 5
     - :doc:`notebooks/course/unit5_filter_diagonalization`
     - 60 min
     - :doc:`notebooks/02_noise_and_long_signals`, sections 2 and 3
   * - 6
     - :doc:`notebooks/course/unit6_noise_and_refine`
     - 75 min
     - :doc:`notebooks/02_noise_and_long_signals`, section 4
   * - 7
     - :doc:`notebooks/course/unit7_poles_and_zeros`
     - 60 min
     - :doc:`notebooks/04_anti_resonances`
   * - 8
     - :doc:`notebooks/course/unit8_ssi`
     - 90 min
     - :doc:`notebooks/05_stochastic_subspace_identification`,
       :doc:`notebooks/06_choosing_an_identification_method`,
       :doc:`notebooks/07_ssi_extreme_noise`

Units 1 to 3 form the core and should be taken in order. After unit 3,
units 4 and 5 (solvers), 6 (accuracy) and 7 and 8 (applications) can be
taken in any order. :doc:`conventions` maps the notation to that of NMR,
optics, structural dynamics and electrical engineering.

For instructors
---------------

Solution cells carry the cell tag ``solution``; in the documentation they
are collapsed, and in JupyterLab and Colab their code is hidden. To hand out
notebooks without solutions, remove those cells:

.. code-block:: bash

   jupyter nbconvert --to notebook --output-dir student \
       --TagRemovePreprocessor.enabled=True \
       --TagRemovePreprocessor.remove_cell_tags solution \
       --ClearOutputPreprocessor.enabled=True \
       notebooks/course/*.ipynb

The notebooks are re-executed weekly in continuous integration, so a change
in pyharminv or its dependencies that breaks them is caught. The signals are
simulated with fixed random seeds, so every number in the text is
reproducible, except in the exercises on a measured tuning fork from
:func:`pyharminv.datasets.tuning_fork` (units 1 and 6), which show what real
data add: a slowly gliding pitch and coloured noise.

.. toctree::
   :hidden:
   :maxdepth: 1

   notebooks/course/unit1_fourier_limit
   notebooks/course/unit2_prony
   notebooks/course/unit3_matrix_pencil
   notebooks/course/unit4_pade
   notebooks/course/unit5_filter_diagonalization
   notebooks/course/unit6_noise_and_refine
   notebooks/course/unit7_poles_and_zeros
   notebooks/course/unit8_ssi
