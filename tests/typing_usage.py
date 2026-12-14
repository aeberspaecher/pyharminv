"""Type-checked by mypy in CI: typical user code must pass without errors.

Not a pytest module (no test functions); ``mypy`` checks it statically.
"""

import json

import numpy as np

from pyharminv import HarmInvResult, harminv, ssi, synthetic_signal

t = 0.1 * np.arange(400)
x = synthetic_signal(t, [3 - 0.05j], [1.0], real=True, noise=1e-3, rng=0)
result: HarmInvResult = harminv(x, 0.1, tol=1e-2, f_min=0.1, f_max=2.0)
lines = result.select(min_magnitude=0.1)
fit = lines.refine(x, 0.1)
table: dict[str, np.ndarray] = fit.table("Hz")
q: np.ndarray = fit.Q
text = json.dumps(fit.to_dict())
back = HarmInvResult.from_dict(json.loads(text))
modes = ssi(np.stack([x, x], axis=1), 0.1, order=4, method="data")
zeta: np.ndarray = modes.damping_ratio
