"""Small measured datasets for teaching and testing.

Each loader returns a :class:`Dataset` with the samples, the sampling
interval and the provenance of the data. The data files ship with the
package; their licences are given in ``attribution`` and ``license`` and in
``NOTICE.md`` next to them. They may differ from the licence of the code.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources

import numpy as np

__all__ = ["Dataset", "tuning_fork"]


@dataclass(frozen=True)
class Dataset:
    """A measured signal with its provenance.

    Attributes
    ----------
    data : numpy.ndarray
        The samples.
    dt : float
        Sampling interval in seconds.
    t0 : float
        Time of the first sample in seconds, relative to the start of the
        original recording.
    description : str
        What was measured and how the data were processed.
    attribution : str
        Credit line to give when using the data.
    license : str
        SPDX identifier of the data licence.
    url : str
        Where the original data can be found.
    """

    data: np.ndarray
    dt: float
    t0: float
    description: str
    attribution: str
    license: str
    url: str

    @property
    def t(self) -> np.ndarray:
        """Sample times in seconds, starting at ``t0``."""
        return self.t0 + self.dt * np.arange(len(self.data))


def tuning_fork() -> Dataset:
    """A struck 440 Hz tuning fork, recorded with a microphone.

    12.5 s of the recording, from 2.0 s (just before the strike) to 14.5 s,
    resampled from 44.1 kHz to 4410 Hz (anti-aliasing FIR filter, then every
    tenth sample), mono, scaled to a peak of 1. The original was distributed
    as a 192 kbit/s MP3.

    The fundamental rings at about 439.7 Hz with a quality factor of several
    thousand; there is a weaker second harmonic near 879 Hz, low-frequency
    room noise, and the decay is not exactly that of a single mode, as one
    expects of a real fork held in a hand.

    Returns
    -------
    Dataset
        Licensed CC BY-SA 4.0 by Siemens Stiftung; give the ``attribution``
        when you use or share it.

    Examples
    --------
    >>> from pyharminv import datasets, harminv
    >>> fork = datasets.tuning_fork()
    >>> round(1 / fork.dt)
    4410
    """
    with resources.files(__package__).joinpath("tuning_fork.npz").open("rb") as fh:
        npz = np.load(fh)
        data = npz["samples"].astype(float) * float(npz["scale"])
        dt, t0 = float(npz["dt"]), float(npz["t0"])
    return Dataset(
        data=data, dt=dt, t0=t0,
        description=("Struck 440 Hz tuning fork, microphone recording; "
                     "2.0 s to 14.5 s of the original, resampled to 4410 Hz, "
                     "mono, peak-normalised."),
        attribution=('"Tuning fork as simple sound", Siemens Stiftung 2016, '
                     "CC BY-SA 4.0, https://medienportal.siemens-stiftung.org/en/"
                     "tuning-fork-as-simple-sound-102027 (excerpt, resampled)"),
        license="CC-BY-SA-4.0",
        url="https://medienportal.siemens-stiftung.org/en/tuning-fork-as-simple-sound-102027",
    )
