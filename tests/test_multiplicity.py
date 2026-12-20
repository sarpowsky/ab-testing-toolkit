"""Tests for multiple-testing corrections."""

from __future__ import annotations

import numpy as np
import pytest
from statsmodels.stats.multitest import multipletests

from experimentkit import multiplicity


def test_holm_matches_statsmodels():
    rng = np.random.default_rng(0)
    p = np.concatenate([rng.uniform(0, 0.2, 12), [0.001, 0.02, 0.5, 0.99]])
    res = multiplicity.holm(p, alpha=0.05)
    reject, adj, _, _ = multipletests(p, alpha=0.05, method="holm")
    assert np.allclose(res.adjusted_p_values, adj)
    assert res.reject == list(reject)


def test_bonferroni_matches_statsmodels():
    p = [0.01, 0.04, 0.03, 0.005, 0.5]
    res = multiplicity.bonferroni(p, alpha=0.05)
    reject, adj, _, _ = multipletests(p, alpha=0.05, method="bonferroni")
    assert np.allclose(res.adjusted_p_values, adj)
    assert res.reject == list(reject)


def test_benjamini_hochberg_matches_statsmodels():
    p = [0.01, 0.04, 0.03, 0.005, 0.5, 0.02]
    res = multiplicity.benjamini_hochberg(p, alpha=0.1)
    reject, adj, _, _ = multipletests(p, alpha=0.1, method="fdr_bh")
    assert np.allclose(res.adjusted_p_values, adj)
    assert res.reject == list(reject)


def test_known_holm_hand_example():
    # Holm: sorted [0.01, 0.02, 0.03]; adj = [0.03, 0.04, 0.04].
    res = multiplicity.holm([0.03, 0.01, 0.02], alpha=0.05)
    assert res.adjusted_p_values == pytest.approx([0.04, 0.03, 0.04])
    assert res.reject == [True, True, True]
    assert res.labels == ["test_0", "test_1", "test_2"]


def test_ordering_and_labels_preserved():
    res = multiplicity.holm([0.2, 0.001], labels=["b", "a"])
    assert res.labels == ["b", "a"]
    assert res.p_values == [0.2, 0.001]
    assert res.adjusted_p_values[1] < res.adjusted_p_values[0]


def test_ties_and_validation():
    res = multiplicity.holm([0.02, 0.02, 0.02])
    reject, adj, _, _ = multipletests([0.02, 0.02, 0.02], method="holm")
    assert np.allclose(res.adjusted_p_values, adj)
    with pytest.raises(ValueError):
        multiplicity.holm([])
    with pytest.raises(ValueError):
        multiplicity.holm([0.1, 1.2])
    with pytest.raises(ValueError):
        multiplicity.apply_correction([0.1], method="unknown")
