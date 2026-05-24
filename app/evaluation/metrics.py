"""Quality evaluation metrics for agent outputs.

Scores each agent finding on:
- Statistical validity: are methods appropriate, p-values correct?
- Business actionability: can a human act on this finding?
- Evidence strength: how many evidence chains, what methods?

Also provides bootstrap confidence intervals for aggregate scores.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class QualityScore:
    """Per-finding quality evaluation."""

    finding_id: str
    agent: str
    statistical_validity: float  # 0-1
    business_actionability: float  # 0-1
    evidence_strength: float  # 0-1
    composite: float  # 0-100

    def describe(self) -> str:
        return (
            f"[{self.agent}] finding {self.finding_id}: "
            f"composite={self.composite:.0f}/100 "
            f"(stat_valid={self.statistical_validity:.2f}, "
            f"actionability={self.business_actionability:.2f}, "
            f"evidence={self.evidence_strength:.2f})"
        )


@dataclass
class AgentQualityReport:
    """Aggregated quality report for one agent."""

    agent: str
    n_findings: int
    mean_composite: float
    ci_lower: float
    ci_upper: float
    per_finding: list[QualityScore]

    def summary(self) -> str:
        return (
            f"{self.agent}: {self.mean_composite:.0f}/100 "
            f"(95% CI: [{self.ci_lower:.0f}, {self.ci_upper:.0f}], "
            f"n={self.n_findings})"
        )


class QualityEvaluator:
    """Evaluates agent output quality across dimensions."""

    def __init__(
        self,
        stat_weight: float = 0.40,
        action_weight: float = 0.35,
        evidence_weight: float = 0.25,
        n_bootstrap: int = 2000,
    ):
        self.stat_weight = stat_weight
        self.action_weight = action_weight
        self.evidence_weight = evidence_weight
        self.n_bootstrap = n_bootstrap
        self._rng = np.random.RandomState(42)

    def score_finding(self, msg_dict: dict) -> QualityScore:
        """Score a single finding from its dictionary representation."""
        agent = msg_dict.get("sender", "unknown")
        fid = msg_dict.get("id", "unknown")
        payload = msg_dict.get("payload", {})
        evidence_list = msg_dict.get("evidence", [])
        confidence = msg_dict.get("confidence", "medium")

        # 1. Statistical validity
        stat_score = self._score_statistical(payload, evidence_list, confidence)

        # 2. Business actionability
        action_score = self._score_actionability(payload, msg_dict.get("content", ""))

        # 3. Evidence strength
        evidence_score = self._score_evidence(evidence_list)

        composite = round(
            (
                stat_score * self.stat_weight
                + action_score * self.action_weight
                + evidence_score * self.evidence_weight
            )
            * 100,
            1,
        )

        return QualityScore(
            finding_id=fid,
            agent=agent,
            statistical_validity=round(stat_score, 4),
            business_actionability=round(action_score, 4),
            evidence_strength=round(evidence_score, 4),
            composite=composite,
        )

    def evaluate_agent(
        self, agent_name: str, messages: list[dict]
    ) -> AgentQualityReport:
        """Evaluate all findings from one agent with bootstrap CI."""
        agent_msgs = [m for m in messages if m.get("sender") == agent_name]
        if not agent_msgs:
            return AgentQualityReport(
                agent=agent_name,
                n_findings=0,
                mean_composite=0.0,
                ci_lower=0.0,
                ci_upper=0.0,
                per_finding=[],
            )

        scores = [self.score_finding(m) for m in agent_msgs]
        composites = np.array([s.composite for s in scores])

        # Bootstrap CI for mean composite
        ci_low, ci_high = self._bootstrap_ci(composites)

        return AgentQualityReport(
            agent=agent_name,
            n_findings=len(scores),
            mean_composite=round(float(np.mean(composites)), 1),
            ci_lower=round(ci_low, 1),
            ci_upper=round(ci_high, 1),
            per_finding=scores,
        )

    def _score_statistical(
        self, payload: dict, evidence: list, confidence: str
    ) -> float:
        """Score statistical validity (0-1)."""
        score = 0.5  # baseline

        # Has evidence
        if evidence:
            score += 0.1
            for e in evidence:
                method = e.get("method", "")
                p_val = e.get("p_value")
                stat = e.get("statistic")
                n = e.get("n_samples", 0)

                # Named statistical methods add credibility
                named_methods = {
                    "gmm_clustering", "silhouette_score", "isolation_forest",
                    "bayesian_changepoint", "causal_inference_backdoor",
                    "dagostino_pearson", "chi_square_uniformity",
                    "pareto_abc", "fp_growth", "cross_agent_synthesis",
                    "descriptive_stats", "iqr_outlier_detection",
                }
                if method in named_methods:
                    score += 0.05

                # Significant p-value
                if p_val is not None and p_val < 0.05:
                    score += 0.05

                # Large sample
                if n and n > 1000:
                    score += 0.03

        # Confidence-based adjustment
        conf_map = {"high": 0.1, "medium": 0.0, "low": -0.1, "speculative": -0.2}
        score += conf_map.get(confidence, 0.0)

        return max(0.0, min(1.0, score))

    def _score_actionability(self, payload: dict, content: str) -> float:
        """Score business actionability (0-1)."""
        score = 0.3  # baseline

        actionable_keywords = [
            "recommend", "strategy", "opportunity", "action",
            "optimize", "improve", "bundle", "segment",
            "建议", "推荐", "策略", "优化",
        ]
        for kw in actionable_keywords:
            if kw in content.lower():
                score += 0.05

        # Has quantitative business metrics
        biz_keys = [
            "total_value", "avg_value", "n_customers", "revenue",
            "pct", "concentration", "lift",
        ]
        for key in biz_keys:
            if key in payload:
                score += 0.04

        return max(0.0, min(1.0, score))

    def _score_evidence(self, evidence: list) -> float:
        """Score evidence strength (0-1)."""
        if not evidence:
            return 0.1

        n = len(evidence)
        # Diminishing returns: 1→0.5, 2→0.7, 3→0.85, 4→0.92, 5→0.96
        score = 0.5 + 0.2 * (1 - np.exp(-0.7 * (n - 1)))

        # Bonus for diverse method types
        methods = {e.get("method", "") for e in evidence}
        if len(methods) >= 2:
            score += 0.1

        return max(0.0, min(1.0, score))

    def _bootstrap_ci(
        self, values: np.ndarray, alpha: float = 0.05
    ) -> tuple[float, float]:
        """Bootstrap percentile confidence interval for the mean."""
        if len(values) == 0:
            return 0.0, 0.0
        if len(values) == 1:
            return float(values[0]), float(values[0])

        n = len(values)
        boot_means = np.zeros(self.n_bootstrap)
        for i in range(self.n_bootstrap):
            sample = self._rng.choice(values, size=n, replace=True)
            boot_means[i] = np.mean(sample)

        ci_low = np.percentile(boot_means, alpha / 2 * 100)
        ci_high = np.percentile(boot_means, (1 - alpha / 2) * 100)
        return float(ci_low), float(ci_high)
