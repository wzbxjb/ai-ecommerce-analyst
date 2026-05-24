"""Tests for the algorithms module.

Verify correctness of:
- CustomerSegmenter (GMM clustering with BIC)
- BayesianChangepointDetector
- AssociationRuleMiner (FP-Growth)
"""

import numpy as np
import pytest

from ..algorithms.clustering import CustomerSegmenter
from ..algorithms.changepoint import BayesianChangepointDetector
from ..algorithms.association import AssociationRuleMiner


# ── Clustering ──────────────────────────────────────────────

def make_blobs(n_samples=300, n_features=3, centers=3, seed=42):
    """Generate synthetic clustered data."""
    rng = np.random.RandomState(seed)
    data = np.zeros((n_samples, n_features))
    true_labels = np.zeros(n_samples, dtype=int)
    n_per = n_samples // centers
    for c in range(centers):
        start = c * n_per
        end = start + n_per if c < centers - 1 else n_samples
        center = rng.randn(n_features) * 3
        data[start:end] = rng.randn(end - start, n_features) + center
        true_labels[start:end] = c
    # Shuffle
    idx = rng.permutation(n_samples)
    return data[idx], true_labels[idx]


class TestCustomerSegmenter:
    def test_fit_returns_expected_structure(self):
        data, _ = make_blobs(n_samples=200, centers=3)
        segmenter = CustomerSegmenter(k_min=2, k_max=5, random_state=42)
        result = segmenter.fit(data, feature_names=["x", "y", "z"])

        assert result.n_clusters >= 2
        assert len(result.labels) == 200
        assert len(result.bic_values) >= 1
        assert 0 <= result.silhouette <= 1
        assert result.converged is True
        assert len(result.cluster_profiles) == result.n_clusters

        for k, profile in result.cluster_profiles.items():
            assert "x" in profile
            assert "y" in profile
            assert "z" in profile

    def test_predict_after_fit(self):
        data, _ = make_blobs(n_samples=200, centers=3)
        segmenter = CustomerSegmenter(k_min=2, k_max=4, random_state=42)
        segmenter.fit(data)
        new_labels = segmenter.predict(data)
        assert len(new_labels) == 200

    def test_predict_before_fit_raises(self):
        segmenter = CustomerSegmenter()
        with pytest.raises(RuntimeError, match="Must call fit"):
            segmenter.predict(np.random.randn(10, 2))

    def test_describe_returns_string(self):
        data, _ = make_blobs(n_samples=100, centers=2)
        segmenter = CustomerSegmenter(k_min=2, k_max=3, random_state=42)
        result = segmenter.fit(data, feature_names=["a", "b", "c"])
        desc = result.describe()
        assert "Optimal clusters" in desc
        assert "Silhouette" in desc

    def test_invalid_k_range_raises(self):
        with pytest.raises(ValueError):
            CustomerSegmenter(k_min=0)
        with pytest.raises(ValueError):
            CustomerSegmenter(k_min=5, k_max=3)

    def test_insufficient_data_raises(self):
        segmenter = CustomerSegmenter(k_min=3)
        with pytest.raises(ValueError):
            segmenter.fit(np.random.randn(2, 3))


# ── Changepoint Detection ───────────────────────────────────

class TestBayesianChangepointDetector:
    def test_no_changepoints_in_stable_series(self):
        """A pure sinusoid with no breaks should yield few/no changepoints."""
        t = np.linspace(0, 4 * np.pi, 200)
        values = np.sin(t) + 0.1 * np.random.randn(200)
        detector = BayesianChangepointDetector(
            hazard_rate=0.01, threshold=0.4, min_segment_length=5
        )
        result = detector.detect(values)
        # Should detect few if any changepoints
        assert result.n_changepoints <= 10  # some false positives ok

    def test_detects_obvious_shift(self):
        """A series with a clear mean shift should be detected."""
        rng = np.random.RandomState(42)
        n = 150
        # Use a larger shift with less noise for reliable detection
        values = np.concatenate([
            rng.normal(10, 0.3, 75),
            rng.normal(30, 0.3, 75),
        ])
        detector = BayesianChangepointDetector(
            hazard_rate=0.05, threshold=0.10, min_segment_length=5
        )
        result = detector.detect(values)
        # With a strong shift and sensitive params, should detect it
        assert result.n_changepoints >= 1

    def test_segments_has_correct_structure(self):
        rng = np.random.RandomState(0)
        values = rng.normal(5, 1, 100)
        detector = BayesianChangepointDetector()
        result = detector.detect(values)
        for seg in result.segments:
            assert "start_idx" in seg
            assert "end_idx" in seg
            assert "mean" in seg
            assert "std" in seg
            assert "n_points" in seg

    def test_invalid_hazard_raises(self):
        with pytest.raises(ValueError):
            BayesianChangepointDetector(hazard_rate=0)
        with pytest.raises(ValueError):
            BayesianChangepointDetector(hazard_rate=1.5)

    def test_1d_input_enforced(self):
        detector = BayesianChangepointDetector()
        with pytest.raises(ValueError):
            detector.detect(np.random.randn(10, 3))

    def test_short_series_returns_empty(self):
        detector = BayesianChangepointDetector(min_segment_length=5)
        result = detector.detect(np.random.randn(5))
        assert result.n_changepoints == 0


# ── Association Rules ───────────────────────────────────────

class TestAssociationRuleMiner:
    def test_empty_transactions(self):
        miner = AssociationRuleMiner()
        result = miner.fit([])
        assert result.n_transactions == 0
        assert result.n_rules == 0

    def test_single_item_baskets(self):
        miner = AssociationRuleMiner(min_support=0.01)
        result = miner.fit([["A"], ["B"], ["A"], ["C"]])
        assert result.n_transactions == 4
        # Single-item baskets can't produce multi-item rules
        assert result.n_rules == 0

    def test_finds_known_rules(self):
        """A → B pattern should be detected in sufficient data."""
        baskets = []
        rng = np.random.RandomState(42)
        for _ in range(100):
            basket = ["A", "B"] if rng.random() < 0.7 else ["C", "D"]
            baskets.append(basket)
        miner = AssociationRuleMiner(
            min_support=0.1, min_confidence=0.5, min_lift=1.0
        )
        result = miner.fit(baskets)
        assert result.n_rules >= 1
        # Should find A → B or B → A
        rule_items = set()
        for r in result.rules:
            rule_items.update(r.antecedents, r.consequents)
        assert "A" in rule_items or "B" in rule_items

    def test_top_rules_sorts_correctly(self):
        baskets = [["A", "B", "C"], ["A", "B"], ["A", "C"], ["B", "C"]] * 20
        miner = AssociationRuleMiner(min_support=0.2, min_confidence=0.3)
        result = miner.fit(baskets)
        if result.n_rules > 0:
            top = result.top_rules(n=3, sort_by="lift")
            lifts = [r.lift for r in top]
            assert lifts == sorted(lifts, reverse=True)

    def test_invalid_sort_raises(self):
        miner = AssociationRuleMiner()
        result = miner.fit([["A", "B"], ["A", "B"], ["C"]])
        if result.n_rules > 0:
            with pytest.raises(ValueError):
                result.top_rules(sort_by="invalid_metric")

    def test_summary_string(self):
        baskets = [["A", "B"], ["A", "C"], ["B", "C"], ["A", "B", "C"]] * 10
        miner = AssociationRuleMiner(min_support=0.2)
        result = miner.fit(baskets)
        s = result.summary()
        assert "Transactions" in s
        assert "Unique items" in s

    def test_invalid_min_support_raises(self):
        with pytest.raises(ValueError):
            AssociationRuleMiner(min_support=0)
        with pytest.raises(ValueError):
            AssociationRuleMiner(min_support=1.5)

    def test_invalid_min_confidence_raises(self):
        with pytest.raises(ValueError):
            AssociationRuleMiner(min_confidence=0)
