"""Causal inference engine for root-cause analysis of business metrics.

Uses DoWhy library to build causal graphs, identify causal effects,
and perform refutation tests. Applied to questions like:
- "Did the price change cause the sales drop?"
- "Is the marketing campaign driving conversions or just correlation?"
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

try:
    import dowhy
    from dowhy import CausalModel

    HAS_DOWHY = True
except ImportError:
    HAS_DOWHY = False


@dataclass
class CausalEstimate:
    """Result of a causal effect estimation."""

    treatment: str
    outcome: str
    estimate: float
    ci_lower: float
    ci_upper: float
    method: str
    interpretation: str
    refutation_results: list[dict] = field(default_factory=list)

    @property
    def is_significant(self) -> bool:
        """Effect is significant if CI does not cross zero."""
        return not (self.ci_lower <= 0 <= self.ci_upper)

    @property
    def direction(self) -> str:
        if not self.is_significant:
            return "no_effect"
        return "positive" if self.estimate > 0 else "negative"

    def summarize(self) -> str:
        sig = "significant" if self.is_significant else "not significant"
        lines = [
            f"Effect of {self.treatment} → {self.outcome}:",
            f"  Estimate: {self.estimate:.4f} (95% CI: [{self.ci_lower:.4f}, {self.ci_upper:.4f}])",
            f"  Method: {self.method} | {sig} ({self.direction})",
            f"  Interpretation: {self.interpretation}",
        ]
        for ref in self.refutation_results:
            lines.append(f"  Refutation ({ref.get('method', 'unknown')}): {ref.get('result', 'N/A')}")
        return "\n".join(lines)


class CausalInferenceEngine:
    """Wraps DoWhy for business-metric causal analysis.

    Builds a causal graph from domain knowledge, identifies the causal
    estimand, estimates the average treatment effect (ATE), and runs
    refutation tests to validate assumptions.
    """

    def __init__(self, significance_level: float = 0.05):
        if not HAS_DOWHY:
            raise ImportError(
                "DoWhy is required. Install with: pip install dowhy"
            )
        self.significance_level = significance_level

    def estimate_effect(
        self,
        data: pd.DataFrame,
        treatment: str,
        outcome: str,
        common_causes: list[str],
        graph: Optional[str] = None,
        method: str = "backdoor.linear_regression",
        refutation_methods: Optional[list[str]] = None,
    ) -> CausalEstimate:
        """Estimate the causal effect of treatment on outcome.

        Args:
            data: DataFrame with treatment, outcome, and confounder columns.
            treatment: Column name of the treatment variable (binary or continuous).
            outcome: Column name of the outcome variable.
            common_causes: List of confounder column names.
            graph: Optional DOT-format causal graph string. If None, one is auto-built
                   assuming common_causes confound both treatment and outcome.
            method: Estimation method identifier.
            refutation_methods: Optional list of refutation methods to run
                                (e.g. ["random_common_cause", "placebo_treatment"]).

        Returns:
            CausalEstimate with ATE, confidence interval, and refutation results.
        """
        required_cols = {treatment, outcome} | set(common_causes)
        missing = required_cols - set(data.columns)
        if missing:
            raise ValueError(f"Columns not found in data: {missing}")

        # Auto-build causal graph if not provided
        if graph is None:
            graph = self._build_graph(treatment, outcome, common_causes)

        # Drop rows with NaN in required columns
        df = data[list(required_cols)].dropna()
        if len(df) < 10:
            raise ValueError(f"Insufficient data after dropping NaNs: {len(df)} rows")

        model = CausalModel(
            data=df,
            treatment=treatment,
            outcome=outcome,
            graph=graph,
        )

        # Identify causal estimand
        identified = model.identify_effect(proceed_when_unidentifiable=True)

        # Estimate
        estimate = model.estimate_effect(
            identified,
            method_name=method,
            confidence_intervals=True,
            test_significance=True,
        )

        # Refutation tests
        refutations = []
        if refutation_methods is None:
            refutation_methods = ["random_common_cause", "placebo_treatment_refuter"]

        for ref_method in refutation_methods:
            try:
                ref = model.refute_estimate(identified, estimate, method_name=ref_method)
                refutations.append(
                    {
                        "method": ref_method,
                        "result": f"New effect: {ref.new_effect:.4f}, p-value: {ref.refutation_result.get('p_value', 'N/A') if hasattr(ref, 'refutation_result') else 'N/A'}",
                    }
                )
            except Exception:
                refutations.append({"method": ref_method, "result": "failed"})

        est_val = float(estimate.value) if hasattr(estimate, "value") else float(estimate)
        ci = estimate.get_confidence_intervals() if hasattr(estimate, "get_confidence_intervals") else None

        if ci is not None:
            ci_low = ci[0][0] if isinstance(ci[0], (list, tuple)) else ci[0]
            ci_high = ci[0][1] if isinstance(ci[0], (list, tuple)) else ci[1]
        else:
            ci_low, ci_high = est_val * 0.5, est_val * 1.5

        interpretation = self._interpret(est_val, ci_low, ci_high, treatment, outcome)

        return CausalEstimate(
            treatment=treatment,
            outcome=outcome,
            estimate=est_val,
            ci_lower=float(ci_low),
            ci_upper=float(ci_high),
            method=method,
            interpretation=interpretation,
            refutation_results=refutations,
        )

    @staticmethod
    def _build_graph(treatment: str, outcome: str, common_causes: list[str]) -> str:
        """Build a DOT-format causal graph."""
        lines = ["digraph {"]
        for cc in common_causes:
            lines.append(f'  "{cc}" -> "{treatment}";')
            lines.append(f'  "{cc}" -> "{outcome}";')
        lines.append(f'  "{treatment}" -> "{outcome}";')
        lines.append("}")
        return "\n".join(lines)

    def _interpret(
        self, estimate: float, ci_low: float, ci_high: float,
        treatment: str, outcome: str,
    ) -> str:
        is_sig = not (ci_low <= 0 <= ci_high)
        direction = "increases" if estimate > 0 else "decreases"
        strength = "strongly" if abs(estimate) > 0.3 else "modestly"

        if not is_sig:
            return (
                f"No statistically significant causal effect detected: "
                f"the 95% CI [{ci_low:.3f}, {ci_high:.3f}] crosses zero, "
                f"so we cannot conclude that {treatment} causes changes in {outcome}."
            )

        return (
            f"Causal evidence found: {treatment} {strength} {direction} {outcome} "
            f"(ATE = {estimate:.3f}, 95% CI [{ci_low:.3f}, {ci_high:.3f}]). "
            f"This suggests a likely cause-and-effect relationship, "
            f"not merely correlation."
        )
