# Data in this directory

The data files here are not covered by the BSD licence of pyharminv's code.

## tuning_fork.npz

"Tuning fork as simple sound", Siemens Stiftung 2016, licensed under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
Source: <https://medienportal.siemens-stiftung.org/en/tuning-fork-as-simple-sound-102027>

Changes: decoded from MP3, mixed to mono, cut to 2.0 s to 14.5 s, resampled
from 44.1 kHz to 4410 Hz with an anti-aliasing FIR filter
(`scipy.signal.decimate(x, 10, ftype="fir")`), normalised to a peak of 1 and
stored as 16-bit integers with a scale factor. This excerpt is distributed
under the same licence, CC BY-SA 4.0.
