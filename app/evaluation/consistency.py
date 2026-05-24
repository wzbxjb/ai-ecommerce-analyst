"""Cross-agent consistency checking.

Verifies that findings from different agents don't logically contradict
each other, and that numerical claims (e.g. totals, means) are internally
consistent across agents.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ConsistencyResult:
    """Output of a cross-agent consistency check."""

    contradictions: list[dict]
    n_contradictions: int
    agreement_score: float  # 0-1, 1 = perfect agreement
    warnings: list[str]

    def is_consistent(self) -> bool:
        return self.n_contradictions == 0

    def summary(self) -> str:
        if self.is_consistent():
            return "All agent findings are consistent — no contradictions detected."
        return (
            f"{self.n_contradictions} contradictions found. "
            f"Agreement score: {self.agreement_score:.2f}. "
            f"Warnings: {'; '.join(self.warnings)}"
        )


class ConsistencyChecker:
    """Checks numerical and semantic consistency across agent findings."""

    def __init__(self, tolerance: float = 0.10):
        """
        Args:
            tolerance: Relative tolerance for numerical comparisons (0.10 = 10%).
        """
        self.tolerance = tolerance

    def check(self, messages: list[dict]) -> ConsistencyResult:
        """Run all consistency checks across agent findings.

        Args:
            messages: List of message dicts from all agents.

        Returns:
            ConsistencyResult with contradictions, agreement score, and warnings.
        """
        contradictions: list[dict] = []
        warnings: list[str] = []

        # Extract numerical claims
        claims = self._extract_numerical_claims(messages)

        # Check 1: Same metric, different values across agents
        metric_groups: dict[str, list[dict]] = {}
        for claim in claims:
            key = f"{claim['metric']}"
            metric_groups.setdefault(key, []).append(claim)

        for key, group in metric_groups.items():
            if len(group) >= 2:
                values = [g["value"] for g in group]
                mean_val = np.mean(values)
                if mean_val != 0:
                    rel_range = (max(values) - min(values)) / abs(mean_val)
                    if rel_range > self.tolerance:
                        contradictions.append({
                            "type": "numerical_disagreement",
                            "metric": key,
                            "values": {g["agent"]: g["value"] for g in group},
                            "relative_range": round(float(rel_range), 3),
                            "severity": "high" if rel_range > 0.5 else "medium",
                        })

        # Check 2: Totals don't sum
        total_claims = [c for c in claims if c.get("claim_type") == "total"]
        segment_claims = [c for c in claims if c.get("claim_type") == "segment_sum"]
        for tc in total_claims:
            for sc in segment_claims:
                if tc["metric"] == sc["metric"]:
                    diff = abs(tc["value"] - sc["value"])
                    rel_diff = diff / max(abs(tc["value"]), 1)
                    if rel_diff > self.tolerance:
                        contradictions.append({
                            "type": "total_mismatch",
                            "metric": tc["metric"],
                            "total": tc["value"],
                            "segment_sum": sc["value"],
                            "relative_diff": round(float(rel_diff), 3),
                            "severity": "high",
                        })

        # Compute agreement score
        n_pairs = sum(
            len(g) * (len(g) - 1) // 2 for g in metric_groups.values() if len(g) >= 2
        )
        if n_pairs > 0:
            agreement = 1.0 - len(contradictions) / max(n_pairs, 1)
        else:
            agreement = 1.0

        return ConsistencyResult(
            contradictions=contradictions,
            n_contradictions=len(contradictions),
            agreement_score=round(max(0.0, min(1.0, agreement)), 3),
            warnings=warnings,
        )

    def _extract_numerical_claims(self, messages: list[dict]) -> list[dict]:
        """Extract numerical claims from message payloads."""
        claims = []
        claim_type_map = {
            "n_rows": "total",
            "total_value": "total",
            "avg_value": "mean",
            "n_customers": "total",
            "n_anomalies": "total",
            "n_clusters": "total",
            "n_findings": "total",
        }

        for msg in messages:
            agent = msg.get("sender", "unknown")
            payload = msg.get("payload", {})

            for key in ["n_rows", "n_customers", "n_anomalies", "n_clusters",
                         "total_value", "avg_value", "n_findings"]:
                if key in payload:
                    val = payload[key]
                    if isinstance(val, (int, float)):
                        claims.append({
                            "agent": agent,
                            "metric": key,
                            "value": float(val),
                            "claim_type": claim_type_map.get(key, "unknown"),
                        })

            # Extract from nested structures
            for seg_key in ["segments", "abc_summary"]:
                if seg_key in payload:
                    nested = payload[seg_key]
                    if isinstance(nested, dict):
                        total = sum(
                            v.get("total_value", 0)
                            for v in nested.values()
                            if isinstance(v, dict)
                        )
                        if total > 0:
                            claims.append({
                                "agent": agent,
                                "metric": "total_value",
                                "value": total,
                                "claim_type": "segment_sum",
                            })

        return claims
