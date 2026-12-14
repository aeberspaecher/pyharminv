# References

The papers this library is based on. They are not redistributed here;
follow the DOI links to the publishers' pages.

* J. Wiersig and J. Main, "Fractal Weyl law for chaotic microcavities:
  Fresnel's laws imply multifractal scattering", Phys. Rev. E **77**,
  036205 (2008), [doi:10.1103/PhysRevE.77.036205](https://doi.org/10.1103/PhysRevE.77.036205).
  Harmonic inversion with Padé approximants.
* P. Gonnet, S. Güttel and L. N. Trefethen, "Robust Padé approximation via
  SVD", SIAM Review **55**, 101–117 (2013),
  [doi:10.1137/110853236](https://doi.org/10.1137/110853236).
  The robust Padé algorithm translated in `src/pyharminv/pade.py`.

`padeapprox.m` and `pade_test.m` are the original MATLAB files from
[Chebfun](https://www.chebfun.org) (BSD 3-clause, see `LICENSES/`), kept
for comparison with the Python translation.
