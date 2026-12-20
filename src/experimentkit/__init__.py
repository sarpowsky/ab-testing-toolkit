"""experimentkit — an A/B testing & experimentation toolkit.

Public API
----------
- :mod:`experimentkit.power` — power and sample-size planning
- :mod:`experimentkit.stats` — two-proportion / two-sample tests and bootstrap CIs
- :mod:`experimentkit.sequential` — Lan–DeMets alpha spending and group-sequential boundaries
- :mod:`experimentkit.cuped` — CUPED variance reduction
- :mod:`experimentkit.ratio` — delta-method inference for ratio metrics
- :mod:`experimentkit.bayesian` — Beta-Binomial and Normal-Normal readouts
- :mod:`experimentkit.multiplicity` — Holm / Bonferroni / Benjamini–Hochberg corrections
- :mod:`experimentkit.srm` — sample-ratio-mismatch chi-square check
"""

from __future__ import annotations

__version__ = "1.0.0"

from . import bayesian, cuped, multiplicity, power, ratio, sequential, srm, stats

__all__ = [
    "__version__",
    "bayesian",
    "cuped",
    "multiplicity",
    "power",
    "ratio",
    "sequential",
    "srm",
    "stats",
]
