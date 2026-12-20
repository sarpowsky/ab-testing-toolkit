"""experimentkit — an A/B testing & experimentation toolkit.

Submodules
----------
- :mod:`experimentkit.power` — power and sample-size planning
- :mod:`experimentkit.stats` — two-proportion / two-sample tests and bootstrap CIs
- :mod:`experimentkit.sequential` — Lan–DeMets alpha spending and group-sequential boundaries
- :mod:`experimentkit.cuped` — CUPED variance reduction
- :mod:`experimentkit.ratio` — delta-method inference for ratio metrics
- :mod:`experimentkit.bayesian` — Beta-Binomial and Normal-Normal readouts
- :mod:`experimentkit.multiplicity` — Holm / Bonferroni / Benjamini–Hochberg corrections
- :mod:`experimentkit.srm` — sample-ratio-mismatch chi-square check

The most-used functions are also re-exported at the package top level.
"""

from __future__ import annotations

__version__ = "1.0.0"

from . import bayesian, cuped, multiplicity, power, ratio, sequential, srm, stats
from .bayesian import (
    BayesianBinaryResult,
    BayesianNormalResult,
    bayes_binary,
    bayes_normal,
    bayes_normal_from_summary,
    recommend,
)
from .cuped import CUPEDResult, cuped_adjust, cuped_test, cuped_theta
from .multiplicity import (
    MultiplicityResult,
    apply_correction,
    benjamini_hochberg,
    bonferroni,
    holm,
)
from .power import (
    PowerResult,
    min_detectable_effect_mean,
    min_detectable_effect_proportion,
    n_for_power,
    power_two_means,
    power_two_proportions,
    simulate_power,
)
from .ratio import (
    DeltaRatioResult,
    RatioABResult,
    delta_method_ratio,
    delta_method_ratio_from_summary,
    ratio_ab_test,
    ratio_ab_test_from_summary,
)
from .sequential import (
    InterimResult,
    SequentialBoundaries,
    alpha_spent,
    always_peek_false_positive_rate,
    analyze_interim,
    boundary_crossing_probability,
    sequential_boundaries,
)
from .srm import SRMResult, srm_check
from .stats import (
    BootstrapCIResult,
    MeanTestResult,
    ObservedPowerResult,
    ProportionTestResult,
    bootstrap_ci,
    power_for_observed,
    two_proportion_test,
    two_sample_mean_test,
    wilson_interval,
)

__all__ = [
    "__version__",
    # modules
    "bayesian",
    "cuped",
    "multiplicity",
    "power",
    "ratio",
    "sequential",
    "srm",
    "stats",
    # power
    "PowerResult",
    "power_two_proportions",
    "power_two_means",
    "min_detectable_effect_proportion",
    "min_detectable_effect_mean",
    "n_for_power",
    "simulate_power",
    # stats
    "ProportionTestResult",
    "MeanTestResult",
    "BootstrapCIResult",
    "ObservedPowerResult",
    "two_proportion_test",
    "two_sample_mean_test",
    "bootstrap_ci",
    "power_for_observed",
    "wilson_interval",
    # sequential
    "SequentialBoundaries",
    "InterimResult",
    "alpha_spent",
    "sequential_boundaries",
    "analyze_interim",
    "boundary_crossing_probability",
    "always_peek_false_positive_rate",
    # cuped
    "CUPEDResult",
    "cuped_theta",
    "cuped_adjust",
    "cuped_test",
    # ratio
    "DeltaRatioResult",
    "RatioABResult",
    "delta_method_ratio",
    "delta_method_ratio_from_summary",
    "ratio_ab_test",
    "ratio_ab_test_from_summary",
    # bayesian
    "BayesianBinaryResult",
    "BayesianNormalResult",
    "bayes_binary",
    "bayes_normal",
    "bayes_normal_from_summary",
    "recommend",
    # multiplicity
    "MultiplicityResult",
    "holm",
    "bonferroni",
    "benjamini_hochberg",
    "apply_correction",
    # srm
    "SRMResult",
    "srm_check",
]
