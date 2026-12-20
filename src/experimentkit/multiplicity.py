"""Multiple-testing corrections: Holm, Bonferroni, Benjamini–Hochberg.

All procedures control error at level ``alpha`` for a family of ``m`` p-values
and return both raw p-values, adjusted p-values (per-test thresholds at which
the test would be rejected), and reject flags.  Adjusted p-values match
``statsmodels.stats.multitest.multipletests``.

References
----------
Holm, S. (1979). A simple sequentially rejective multiple test procedure.
*Scandinavian Journal of Statistics* 6(2), 65–70.
Bonferroni, C. (1936). Teoria statistica delle classi e calcolo delle
probabilità. *Pubblicazioni del R Istituto Superiore di Scienze Economiche e
Commerciali di Firenze* 8, 3–62.
Benjamini, Y. & Hochberg, Y. (1995). Controlling the false discovery rate: a
practical and powerful approach to multiple testing. *Journal of the Royal
Statistical Society: Series B* 57(1), 289–300.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ._base import BaseResult

__all__ = [
    "MultiplicityResult",
    "holm",
    "bonferroni",
    "benjamini_hochberg",
    "apply_correction",
]


@dataclass
class MultiplicityResult(BaseResult):
    """Result of a multiple-testing correction.

    Attributes
    ----------
    method : str
        ``'holm'``, ``'bonferroni'`` or ``'benjamini-hochberg'``.
    alpha : float
        Family-wise error rate (or FDR for BH) target.
    labels : list[str]
        Optional test labels (defaults to ``test_0``, ``test_1``, ...).
    p_values : list[float]
        Raw input p-values in original order.
    adjusted_p_values : list[float]
        Adjusted p-values in original order.
    reject : list[bool]
        Reject flags in original order (``adjusted_p_values <= alpha``).
    raw_reject : list[bool]
        Unadjusted flags (``p_values <= alpha``) for convenience.
    n_tests : int
        Family size ``m``.
    """

    method: str
    alpha: float
    labels: list[str]
    p_values: list[float]
    adjusted_p_values: list[float]
    reject: list[bool]
    raw_reject: list[bool]
    n_tests: int


def _prepare(
    p_values: Sequence[float], labels: Sequence[str] | None
) -> tuple[np.ndarray, list[str]]:
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1 or p.size == 0:
        raise ValueError("p_values must be a non-empty 1-D sequence")
    if not np.all(np.isfinite(p)):
        raise ValueError("p_values must be finite")
    if np.any((p < 0) | (p > 1)):
        raise ValueError("p_values must lie in [0, 1]")
    if labels is None:
        lab = [f"test_{i}" for i in range(p.size)]
    else:
        if len(labels) != p.size:
            raise ValueError("labels must have the same length as p_values")
        lab = [str(x) for x in labels]
    return p, lab


def _finalize(
    method: str,
    alpha: float,
    labels: list[str],
    p: np.ndarray,
    adjusted: np.ndarray,
) -> MultiplicityResult:
    adjusted = np.clip(adjusted, 0.0, 1.0)
    return MultiplicityResult(
        method=method,
        alpha=float(alpha),
        labels=labels,
        p_values=[float(x) for x in p],
        adjusted_p_values=[float(x) for x in adjusted],
        reject=[bool(x <= alpha) for x in adjusted],
        raw_reject=[bool(x <= alpha) for x in p],
        n_tests=int(p.size),
    )


def _validate_alpha(alpha: float) -> None:
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")


def holm(
    p_values: Sequence[float],
    alpha: float = 0.05,
    labels: Sequence[str] | None = None,
) -> MultiplicityResult:
    """Holm–Bonferroni step-down procedure (FWER control).

    Order p-values ``p_(1) <= ... <= p_(m)``.  Adjusted p-values are
    ``p̃_(i) = min(1, max_{j<=i} (m − j + 1) p_(j))`` for ``i = 1..m``; reject
    test ``(i)`` while ``p̃_(j) <= alpha`` sequentially (equivalent to
    ``p̃_(i) <= alpha``).  Uniformly more powerful than Bonferroni and valid
    under arbitrary dependence.
    """
    _validate_alpha(alpha)
    p, lab = _prepare(p_values, labels)
    m = p.size
    order = np.argsort(p, kind="mergesort")
    ranked = p[order] * (m - np.arange(m))
    adj_sorted = np.minimum(1.0, np.maximum.accumulate(ranked))
    adjusted = np.empty(m, dtype=float)
    adjusted[order] = adj_sorted
    return _finalize("holm", alpha, lab, p, adjusted)


def bonferroni(
    p_values: Sequence[float],
    alpha: float = 0.05,
    labels: Sequence[str] | None = None,
) -> MultiplicityResult:
    """Bonferroni correction: ``p̃_i = min(1, m p_i)``."""
    _validate_alpha(alpha)
    p, lab = _prepare(p_values, labels)
    adjusted = np.minimum(1.0, p * p.size)
    return _finalize("bonferroni", alpha, lab, p, adjusted)


def benjamini_hochberg(
    p_values: Sequence[float],
    alpha: float = 0.05,
    labels: Sequence[str] | None = None,
) -> MultiplicityResult:
    """Benjamini–Hochberg step-up procedure (FDR control).

    With ordered p-values ``p_(1) <= ... <= p_(m)``, adjusted p-values are
    ``p̃_(i) = min(1, min_{j>=i} m p_(j) / j)``.  Reject ``p̃_(i) <= alpha``.
    Valid under independence or PRDS positive dependence.
    """
    _validate_alpha(alpha)
    p, lab = _prepare(p_values, labels)
    m = p.size
    order = np.argsort(p, kind="mergesort")
    ranked = p[order] * m / np.arange(1, m + 1)
    adj_sorted = np.minimum(1.0, np.minimum.accumulate(ranked[::-1])[::-1])
    adjusted = np.empty(m, dtype=float)
    adjusted[order] = adj_sorted
    return _finalize("benjamini-hochberg", alpha, lab, p, adjusted)


def apply_correction(
    p_values: Sequence[float],
    method: str = "holm",
    alpha: float = 0.05,
    labels: Sequence[str] | None = None,
) -> MultiplicityResult:
    """Dispatch to ``holm``, ``bonferroni`` or ``benjamini_hochberg`` by name."""
    key = method.lower().replace("_", "-")
    dispatch = {
        "holm": holm,
        "holm-bonferroni": holm,
        "bonferroni": bonferroni,
        "benjamini-hochberg": benjamini_hochberg,
        "bh": benjamini_hochberg,
        "fdr-bh": benjamini_hochberg,
    }
    if key not in dispatch:
        raise ValueError(f"unknown correction method: {method!r}")
    return dispatch[key](p_values, alpha=alpha, labels=labels)
