"""Sample Ratio Mismatch (SRM) chi-square diagnostic.

An SRM check tests whether the observed allocation across experiment arms is
consistent with the intended randomisation ratio using Pearson's chi-square
goodness-of-fit statistic:

``χ² = Σ_a (O_a − E_a)² / E_a``, with ``E_a = N · r_a`` and ``r_a`` the
expected allocation proportions; under H0, ``χ² ~ χ²_{A−1}``.  A low p-value
indicates a mismatch between observed and expected traffic shares — a common
symptom of assignment/logging bugs, bot filtering or trigger-rate differences.

References
----------
Kohavi, R., Tang, D. & Xu, Y. (2020). *Trustworthy Online Controlled
Experiments: A Practical Guide to A/B Testing*. Cambridge University Press.
Fabijan, A. et al. (2019). Diagnosing sample ratio mismatch in online
controlled experiments: categorizing, detecting, and preventing. *KDD*.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats

from ._base import BaseResult

__all__ = ["SRMResult", "srm_check"]


@dataclass
class SRMResult(BaseResult):
    """Result of a chi-square sample ratio mismatch check."""

    labels: list[str]
    observed: list[int]
    total: int
    expected_ratios: list[float]
    expected_counts: list[float]
    observed_proportions: list[float]
    relative_differences: list[float]
    chi2_stat: float
    dof: int
    p_value: float
    alpha: float
    srm_detected: bool
    max_abs_relative_difference: float
    min_expected_count: float
    warning: str | None


def srm_check(
    counts: Sequence[int] | Mapping[str, int],
    expected_ratios: Sequence[float] | None = None,
    alpha: float = 0.05,
    labels: Sequence[str] | None = None,
) -> SRMResult:
    """Chi-square goodness-of-fit test for sample ratio mismatch.

    Parameters
    ----------
    counts : sequence of int or mapping
        Observed unit counts per arm.  A mapping ``{arm: count}`` preserves arm
        names as labels.
    expected_ratios : sequence of float, optional
        Expected allocation weights per arm (need not sum to 1; normalised
        internally).  Defaults to equal allocation across arms.
    alpha : float, default 0.05
        Threshold at which ``srm_detected`` is flagged.  Report the exact
        p-value alongside the flag; stricter operational thresholds (e.g. 0.01
        or 0.001) can be passed explicitly.
    labels : sequence of str, optional
        Arm labels when ``counts`` is a sequence.  Ignored for mappings.

    Returns
    -------
    SRMResult
        Observed vs expected counts, relative differences, chi-square
        statistic, degrees of freedom, p-value and detection flag.

    Notes
    -----
    The chi-square approximation is reliable when expected counts are >= 5;
    a ``warning`` string is populated otherwise.  This diagnostic assumes
    independent, equally-eligible users and no legitimate trigger-rate
    differences driven by the assignment itself; it cannot distinguish
    benign causes from harmful ones.
    """
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if isinstance(counts, Mapping):
        lab = [str(k) for k in counts.keys()]
        raw_values = list(counts.values())
    else:
        raw_values = counts
        lab = []
    obs = np.asarray(raw_values, dtype=float).ravel()
    if np.any(~np.isfinite(obs)) or np.any(obs < 0):
        raise ValueError("counts must be non-negative finite numbers")
    if np.any(obs != np.floor(obs)):
        raise ValueError("counts must be whole numbers")
    if not isinstance(counts, Mapping):
        if labels is None:
            lab = [f"arm_{i}" for i in range(obs.size)]
        else:
            if len(labels) != obs.size:
                raise ValueError("labels must match counts length")
            lab = [str(x) for x in labels]
    k = obs.size
    if k < 2:
        raise ValueError("need at least two arms for an SRM check")
    total = int(obs.sum())
    if total <= 0:
        raise ValueError("total count must be positive")

    if expected_ratios is None:
        weights = np.full(k, 1.0 / k)
    else:
        w = np.asarray(expected_ratios, dtype=float)
        if w.ndim != 1 or w.size != k:
            raise ValueError("expected_ratios must match counts length")
        if np.any(w <= 0) or not np.all(np.isfinite(w)):
            raise ValueError("expected_ratios must be positive finite numbers")
        weights = w / w.sum()
    expected = total * weights
    rel_diff = (obs - expected) / expected
    chi2 = float(np.sum((obs - expected) ** 2 / expected))
    dof = int(k - 1)
    p_value = float(stats.chi2.sf(chi2, dof))
    detected = bool(p_value < alpha)
    min_expected = float(expected.min())
    warning = None
    if min_expected < 5:
        warning = (
            "Minimum expected count is below 5; chi-square approximation may be inaccurate."
        )
    return SRMResult(
        labels=lab,
        observed=[int(x) for x in obs],
        total=total,
        expected_ratios=[float(x) for x in weights],
        expected_counts=[float(x) for x in expected],
        observed_proportions=[float(x) for x in obs / total],
        relative_differences=[float(x) for x in rel_diff],
        chi2_stat=chi2,
        dof=dof,
        p_value=p_value,
        alpha=float(alpha),
        srm_detected=detected,
        max_abs_relative_difference=float(np.max(np.abs(rel_diff))),
        min_expected_count=min_expected,
        warning=warning,
    )
