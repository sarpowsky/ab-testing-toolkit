"""Sequential testing with Lan–DeMets alpha spending and group-sequential boundaries.

Method
------
For a two-sided test with at most ``K`` analyses at information fractions
``0 < t_1 < ... < t_K = 1`` (``t_k = n_k / n_max``), the cumulative Type I error
spent by look ``k`` is ``α*(t_k)``.  The Lan–DeMets (1983) approach fixes a
spending function *a priori* and derives boundaries ``b_k`` so that, under H0,
the probability of ever crossing ``|Z_k| ≥ b_k`` by look ``k`` equals
``α*(t_k)``.  Interim test statistics follow a multivariate normal with
``Cov(Z_j, Z_k) = sqrt(t_j / t_k)`` for ``j < k``, equivalently a Brownian motion
in information time with independent increments.

Spending functions (cumulative two-sided α)
------------------------------------------
- **O'Brien–Fleming-like (Lan–DeMets)**: ``α*(t) = 2 (1 − Φ(z_{1−α/2} / √t))``.
  Very little α spent early (strict early boundaries); at ``t = 1`` equals ``α``.
- **Pocock-like (Lan–DeMets)**: ``α*(t) = α ln(1 + (e − 1) t)``.

Boundary computation
--------------------
Boundaries are computed deterministically by recursive numerical integration of
the Markov transition of the canonical Brownian z-process,
``Z_k | Z_{k−1} = u ~ N(u √(t_{k−1}/t_k), 1 − t_{k−1}/t_k)``, on a uniform
z-grid (Armitage–McPherson–Rowe style recursion, cf. Jennison & Turnbull 2000,
Ch. 19).  At each look the unnormalised continuation sub-density ``g_k`` is
propagated from the previous truncated sub-density; the boundary ``b_k`` solves
``∫_{|z| < b_k} g_k(z) dz = 1 − α*(t_k)`` (equivalently, cumulative crossing
probability equals ``α*(t_k)``).  This avoids Monte Carlo noise and is fast for
``K`` up to a few dozen looks.

References
----------
Lan, K.K.G. & DeMets, D.L. (1983). Discrete sequential boundaries for clinical
trials. *Biometrika* 70(3), 659–663.
O'Brien, P.C. & Fleming, T.R. (1979). A multiple testing procedure for clinical
trials. *Biometrics* 35(3), 549–556.
Pocock, S.J. (1977). Group sequential methods in the design and analysis of
clinical trials. *Biometrika* 64(2), 191–199.
Jennison, C. & Turnbull, B.W. (2000). *Group Sequential Methods with
Applications to Clinical Trials*. Chapman & Hall/CRC.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats

from ._base import BaseResult

__all__ = [
    "SequentialBoundaries",
    "InterimResult",
    "alpha_spent",
    "sequential_boundaries",
    "analyze_interim",
    "boundary_crossing_probability",
    "always_peek_false_positive_rate",
]


@dataclass
class SequentialBoundaries(BaseResult):
    """Group-sequential two-sided boundaries at each interim look.

    Attributes
    ----------
    n_looks : int
        Number of analyses ``K``.
    alpha : float
        Overall two-sided Type I error rate.
    spending : str
        Spending function name (``'obf'`` or ``'pocock'``).
    information_fractions : list[float]
        ``t_k = n_k / n_max`` for each look (last equals 1).
    cumulative_alpha_spent : list[float]
        ``α*(t_k)`` cumulative two-sided alpha spent by look ``k``.
    alpha_increment : list[float]
        Incremental alpha spent at each look.
    boundary_z : list[float]
        Two-sided z boundaries; reject at look ``k`` if ``|Z_k| >= boundary_z[k]``.
    boundary_p : list[float]
        Equivalent nominal two-sided p-value thresholds
        ``2 (1 − Φ(boundary_z[k]))``; reject if nominal two-sided p is smaller.
    crossing_probability : list[float]
        Numerical cumulative crossing probability under H0 at each look
        (should equal ``cumulative_alpha_spent`` to integration tolerance).
    """

    n_looks: int
    alpha: float
    spending: str
    information_fractions: list[float]
    cumulative_alpha_spent: list[float]
    alpha_increment: list[float]
    boundary_z: list[float]
    boundary_p: list[float]
    crossing_probability: list[float]


@dataclass
class InterimResult(BaseResult):
    """Result of evaluating an interim test statistic against a schedule."""

    look_index: int
    z_stat: float
    nominal_p: float
    boundary_z: float
    boundary_p: float
    alpha_spent: float
    reject: bool
    decision: str
    information_fraction: float


def _validate_spending(spending: str) -> None:
    if spending not in {"obf", "pocock"}:
        raise ValueError("spending must be 'obf' or 'pocock'")


def alpha_spent(
    t: float | np.ndarray,
    alpha: float = 0.05,
    spending: str = "obf",
) -> float | np.ndarray:
    """Cumulative two-sided alpha spent by information fraction ``t``.

    Parameters
    ----------
    t : float or array-like
        Information fraction(s) in ``[0, 1]``.  ``t = 0`` spends 0; ``t = 1``
        spends the full ``alpha``.
    alpha : float, default 0.05
        Overall two-sided Type I error rate.
    spending : {'obf', 'pocock'}, default 'obf'
        - ``'obf'``: ``2 (1 − Φ(z_{1−α/2} / √t))`` (O'Brien–Fleming-like).
        - ``'pocock'``: ``α ln(1 + (e − 1) t)`` (Pocock-like).
    """
    _validate_spending(spending)
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    t_arr = np.asarray(t, dtype=float)
    if np.any(t_arr < 0) or np.any(t_arr > 1):
        raise ValueError("information fraction t must lie in [0, 1]")
    scalar = t_arr.ndim == 0
    t_flat = np.atleast_1d(t_arr)

    if spending == "obf":
        z_crit = float(stats.norm.ppf(1 - alpha / 2))
        spent = np.zeros_like(t_flat)
        pos = t_flat > 0
        spent[pos] = 2 * stats.norm.sf(z_crit / np.sqrt(t_flat[pos]))
    else:
        e = np.e
        spent = alpha * np.log1p((e - 1) * t_flat)
    spent = np.minimum(spent, alpha)
    if scalar:
        return float(spent[0])
    return spent


def _z_alpha(alpha: float) -> float:
    return float(stats.norm.ppf(1 - alpha / 2))


def _integration_grid(limit: float, grid_size: int) -> tuple[np.ndarray, float]:
    if grid_size < 201:
        raise ValueError("grid_size must be >= 201")
    if grid_size % 2 == 0:
        grid_size += 1
    z = np.linspace(-limit, limit, grid_size)
    h = float(z[1] - z[0])
    return z, h


def _propagate(
    f_prev: np.ndarray,
    z: np.ndarray,
    h: float,
    r: float,
    s: float,
) -> np.ndarray:
    """Propagate continuation sub-density one look via Gaussian transition.

    ``g(z) = ∫ f_prev(u) (1/s) φ((z − r u)/s) du`` with ``r = sqrt(t_{k-1}/t_k)``
    and ``s = sqrt(1 − t_{k-1}/t_k)``.  Trapezoid quadrature on the uniform grid
    (interior weights 1, endpoints 1/2).
    """
    inv_s = 1.0 / s
    # Pairwise normal kernel; 2D array of size grid_size² (fast for K <= 50).
    diff = (z[:, None] - r * z[None, :]) * inv_s
    kernel = np.exp(-0.5 * diff * diff) * (inv_s / np.sqrt(2 * np.pi))
    contrib = kernel * f_prev[None, :]
    g = contrib.sum(axis=1)
    # Endpoint halving for trapezoid rule.
    g -= 0.5 * (contrib[:, 0] + contrib[:, -1])
    g *= h
    return g


def _find_boundary(
    g: np.ndarray, z: np.ndarray, target_survival_fraction: float
) -> float:
    """Find b > 0 with ∫_{|z|<b} g / ∫ g = target_survival_fraction."""
    # Cumulative trapezoid integral.
    seg = 0.5 * (g[1:] + g[:-1]) * np.diff(z)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]
    if total <= 0:
        return float("inf")
    half = (len(z) - 1) // 2
    z_pos = z[half:]
    # S(b) = ∫_{-b}^{b} g, for b on positive grid points.
    # cum at +z_i minus cum at -z_i (grid symmetric).
    s_pos = cum[half:] - cum[: half + 1][::-1]
    s_frac = s_pos / total
    target = float(target_survival_fraction)
    if s_frac[-1] <= target:
        return float(z_pos[-1])
    # s_frac is increasing; find first index where it reaches target.
    idx = int(np.searchsorted(s_frac, target))
    if idx <= 0:
        return 0.0
    # Linear interpolation between grid points; refine with local polynomial
    # inversion of the monotone cumulative curve.
    x0, x1 = s_frac[idx - 1], s_frac[idx]
    y0, y1 = z_pos[idx - 1], z_pos[idx]
    if x1 == x0:
        return float(y1)
    return float(y0 + (target - x0) * (y1 - y0) / (x1 - x0))


def _compute_boundaries_z(
    t: np.ndarray,
    alpha: float,
    spending: str,
    grid_size: int = 2001,
    limit: float | None = None,
) -> tuple[list[float], list[float]]:
    """Compute two-sided z boundaries and cumulative crossing probabilities."""
    k = len(t)
    z_crit = _z_alpha(alpha)
    spent = np.asarray(alpha_spent(t, alpha=alpha, spending=spending), dtype=float)

    if limit is None:
        # Ensure the first-look boundary is comfortably inside the grid.
        if spending == "obf":
            est_first = z_crit / np.sqrt(t[0])
        else:
            est_first = float(stats.norm.isf(max(spent[0] / 2, 1e-300)))
        limit = float(max(10.0, est_first + 4.0))
        limit = min(limit, 50.0)
    z, h = _integration_grid(limit, grid_size)

    boundaries: list[float] = []
    crossing: list[float] = []
    survival_target_prev = 1.0
    f_prev: np.ndarray | None = None

    for i in range(k):
        if i == 0:
            g = stats.norm.pdf(z)
            g = g / np.trapezoid(g, z)
        else:
            r = float(np.sqrt(t[i - 1] / t[i]))
            s = float(np.sqrt(max(1.0 - t[i - 1] / t[i], 0.0)))
            if s <= 1e-12:
                g = f_prev * 0.0
                # Degenerate identical information fractions: replicate kernel.
                idx = int(np.argmin(np.abs(z)))
                g[idx] = survival_target_prev / h
            else:
                g = _propagate(f_prev, z, h, r, s)
                area = np.trapezoid(g, z)
                if area > 0:
                    g = g * (survival_target_prev / area)
        survival_after = 1.0 - spent[i]
        # Numerical safety: fraction of pre-look mass that continues.
        fraction = survival_after / survival_target_prev
        fraction = min(max(fraction, 0.0), 1.0)
        b = _find_boundary(g, z, fraction)
        boundaries.append(float(b))
        # Truncate to continuation region.
        f_prev = np.where(np.abs(z) < b, g, 0.0)
        # Re-normalise for numerical stability: integral of f_prev = survival_after.
        area = np.trapezoid(f_prev, z)
        if area > 0:
            f_prev = f_prev * (survival_after / area)
        crossing.append(float(1.0 - survival_after))
        survival_target_prev = survival_after
    return boundaries, crossing


def sequential_boundaries(
    n_looks: int,
    alpha: float = 0.05,
    spending: str = "obf",
    t: Sequence[float] | None = None,
    grid_size: int = 2001,
    limit: float | None = None,
) -> SequentialBoundaries:
    """Compute Lan–DeMets group-sequential boundaries for ``n_looks`` analyses.

    Parameters
    ----------
    n_looks : int
        Number of interim analyses ``K >= 1``.
    alpha : float, default 0.05
        Overall two-sided Type I error rate.
    spending : {'obf', 'pocock'}, default 'obf'
        Alpha-spending function.
    t : sequence of float, optional
        Strictly increasing information fractions in (0, 1] with last equal to
        1.  Defaults to equally spaced ``k / K`` for ``k = 1..K``.
    grid_size : int, default 2001
        Number of z-grid points for recursive numerical integration.
    limit : float, optional
        Half-width of the integration grid; chosen automatically by default.

    Returns
    -------
    SequentialBoundaries
        Two-sided z boundaries, nominal two-sided p thresholds, alpha spent
        increments, and numerical cumulative crossing probabilities.
    """
    _validate_spending(spending)
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if n_looks < 1:
        raise ValueError("n_looks must be >= 1")
    if t is None:
        t_arr = np.arange(1, n_looks + 1, dtype=float) / n_looks
    else:
        t_arr = np.asarray(t, dtype=float)
        if t_arr.ndim != 1 or len(t_arr) != n_looks:
            raise ValueError("t must have length n_looks")
        if np.any(t_arr <= 0) or np.any(t_arr > 1) or np.any(np.diff(t_arr) <= 0):
            raise ValueError("t must be strictly increasing in (0, 1]")
        if not np.isclose(t_arr[-1], 1.0):
            raise ValueError("last information fraction must equal 1")
    spent = np.asarray(alpha_spent(t_arr, alpha=alpha, spending=spending), dtype=float)
    boundaries, _ = _compute_boundaries_z(
        t_arr, alpha, spending, grid_size=grid_size, limit=limit
    )
    # Verify calibration by an independent crossing-probability pass over the
    # computed barriers (not merely echoing the spending targets).
    crossing = _crossing_probability_curve(boundaries, t_arr, grid_size, limit)
    increments = np.diff(np.concatenate([[0.0], spent]))
    boundary_p = [float(2 * stats.norm.sf(b)) if np.isfinite(b) else 0.0 for b in boundaries]
    return SequentialBoundaries(
        n_looks=int(n_looks),
        alpha=float(alpha),
        spending=spending,
        information_fractions=[float(x) for x in t_arr],
        cumulative_alpha_spent=[float(x) for x in spent],
        alpha_increment=[float(x) for x in increments],
        boundary_z=[float(b) for b in boundaries],
        boundary_p=boundary_p,
        crossing_probability=[float(c) for c in crossing],
    )


def _crossing_probability_curve(
    boundaries_z: Sequence[float],
    t_arr: np.ndarray,
    grid_size: int,
    limit: float | None,
) -> list[float]:
    """Cumulative H0 crossing probabilities by look for fixed z barriers."""
    b_arr = np.asarray(boundaries_z, dtype=float)
    k = len(b_arr)
    if limit is None:
        limit = float(min(50.0, max(10.0, float(np.max(b_arr)) + 4.0)))
    z, h = _integration_grid(limit, grid_size)
    survival_prev = 1.0
    crossing = 0.0
    cumulative: list[float] = []
    f_prev: np.ndarray | None = None
    for i in range(k):
        if i == 0:
            g = stats.norm.pdf(z)
            g = g / np.trapezoid(g, z)
        else:
            r = float(np.sqrt(t_arr[i - 1] / t_arr[i]))
            s = float(np.sqrt(max(1.0 - t_arr[i - 1] / t_arr[i], 0.0)))
            if s <= 1e-12:
                g = f_prev.copy()
            else:
                g = _propagate(f_prev, z, h, r, s)
                area = np.trapezoid(g, z)
                if area > 0:
                    g = g * (survival_prev / area)
        cum = np.concatenate([[0.0], np.cumsum(0.5 * (g[1:] + g[:-1]) * np.diff(z))])
        inside = float(np.interp(b_arr[i], z, cum) - np.interp(-b_arr[i], z, cum))
        inside = min(max(inside, 0.0), survival_prev)
        crossing += max(survival_prev - inside, 0.0)
        cumulative.append(float(min(max(crossing, 0.0), 1.0)))
        survival_prev = inside
        f_prev = np.where(np.abs(z) < b_arr[i], g, 0.0)
        area = np.trapezoid(f_prev, z)
        if area > 0:
            f_prev = f_prev * (inside / area)
    return cumulative


def boundary_crossing_probability(
    boundaries_z: Sequence[float],
    t: Sequence[float] | None = None,
    grid_size: int = 2001,
    limit: float | None = None,
) -> float:
    """Probability that a Brownian z-process ever crosses given two-sided bars.

    Computes ``P(∃k : |Z_k| >= b_k)`` under H0 with ``Cov(Z_j, Z_k) = sqrt(t_j/t_k)``
    using deterministic recursive numerical integration.  Useful for
    calibrating fixed and naive peeking rules and for tests.
    """
    b_arr = np.asarray(boundaries_z, dtype=float)
    if b_arr.ndim != 1 or len(b_arr) == 0:
        raise ValueError("boundaries_z must be a non-empty 1-D sequence")
    if np.any(b_arr <= 0):
        raise ValueError("boundaries_z must be positive")
    k = len(b_arr)
    if t is None:
        t_arr = np.arange(1, k + 1, dtype=float) / k
    else:
        t_arr = np.asarray(t, dtype=float)
        if t_arr.ndim != 1 or len(t_arr) != k:
            raise ValueError("t must have length equal to boundaries_z")
        if np.any(t_arr <= 0) or np.any(t_arr > 1) or np.any(np.diff(t_arr) <= 0):
            raise ValueError("t must be strictly increasing in (0, 1]")
        if not np.isclose(t_arr[-1], 1.0):
            raise ValueError("last information fraction must equal 1")
    return float(_crossing_probability_curve(b_arr, t_arr, grid_size, limit)[-1])


def always_peek_false_positive_rate(n_looks: int, alpha: float = 0.05) -> float:
    """Exact-ish H0 crossing probability for naive repeated testing at every look.

    Rejects at any look with two-sided ``p < alpha`` (constant z boundary
    ``z_{1−α/2}``) under equal information increments.  This is the expected
    false-positive inflation of always-peek monitoring.
    """
    if n_looks < 1:
        raise ValueError("n_looks must be >= 1")
    z_crit = _z_alpha(alpha)
    return boundary_crossing_probability([z_crit] * n_looks)


def analyze_interim(
    z_stat: float | None = None,
    effect: float | None = None,
    se: float | None = None,
    look_index: int = 0,
    boundaries: SequentialBoundaries | None = None,
    alpha: float = 0.05,
    spending: str = "obf",
    n_looks: int | None = None,
) -> InterimResult:
    """Evaluate an interim z-statistic against a sequential boundary schedule.

    Parameters
    ----------
    z_stat : float, optional
        Standardised test statistic at the current look (effect / se).  Provide
        either ``z_stat`` or both ``effect`` and ``se``.
    effect, se : float, optional
        Observed effect and its standard error; converted to ``z_stat = effect / se``.
    look_index : int, default 0
        0-based index of the current look (0 = first interim analysis).
    boundaries : SequentialBoundaries, optional
        Precomputed schedule.  If omitted, ``n_looks`` is required and the
        schedule is generated from ``n_looks``, ``alpha`` and ``spending``.
    alpha : float, default 0.05
        Used only when ``boundaries`` is omitted.
    spending : str, default 'obf'
        Used only when ``boundaries`` is omitted.
    n_looks : int, optional
        Total looks used only when ``boundaries`` is omitted.

    Returns
    -------
    InterimResult
        ``reject``, ``decision`` ('reject' or 'continue'), nominal two-sided p,
        boundary in z and p units, and cumulative alpha spent at this look.
    """
    if boundaries is None:
        if n_looks is None:
            raise ValueError(
                "provide precomputed boundaries or n_looks when boundaries is omitted "
                "(the total number of planned looks cannot be inferred from look_index)"
            )
        boundaries = sequential_boundaries(int(n_looks), alpha=alpha, spending=spending)
    if z_stat is None:
        if effect is None or se is None:
            raise ValueError("provide z_stat or both effect and se")
        if se <= 0:
            raise ValueError("se must be positive")
        z_stat = float(effect / se)
    z_stat = float(z_stat)
    if not 0 <= look_index < boundaries.n_looks:
        raise ValueError(
            f"look_index must be in [0, {boundaries.n_looks - 1}], got {look_index}"
        )
    b = boundaries.boundary_z[look_index]
    nominal_p = float(2 * stats.norm.sf(abs(z_stat)))
    reject = bool(abs(z_stat) >= b)
    return InterimResult(
        look_index=int(look_index),
        z_stat=z_stat,
        nominal_p=nominal_p,
        boundary_z=float(b),
        boundary_p=float(boundaries.boundary_p[look_index]),
        alpha_spent=float(boundaries.cumulative_alpha_spent[look_index]),
        reject=reject,
        decision="reject" if reject else "continue",
        information_fraction=float(boundaries.information_fractions[look_index]),
    )
