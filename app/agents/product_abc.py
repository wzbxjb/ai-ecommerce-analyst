"""Product ABC Agent — Pareto analysis + FP-Growth association rules.

Combines:
1. ABC (Pareto) classification: which categories/products drive revenue
2. FP-Growth association mining: which products are bought together
for cross-sell and bundle strategy recommendations.
"""

from typing import Any, Optional

import numpy as np
import pandas as pd

from . import (
    BaseAgent,
    AgentContext,
    ConfidenceLevel,
    Evidence,
    Message,
    MessageType,
)
from ..algorithms.association import AssociationRuleMiner


class ProductABCAgent(BaseAgent):
    name = "product_abc"
    description = "Pareto product classification + FP-Growth cross-sell mining"

    def __init__(
        self,
        min_support: float = 0.01,
        min_confidence: float = 0.5,
        min_lift: float = 1.2,
    ):
        super().__init__()
        self.min_support = min_support
        self.min_confidence = min_confidence
        self.min_lift = min_lift
        self._abc_result: Optional[dict] = None
        self._association_result: Optional[dict] = None

    def analyze(
        self,
        data: Any,
        context: AgentContext,
        category_col: str = "category",
        value_col: str = "amount",
        product_col: str = "product_name",
        order_col: str = "order_id",
        **kwargs,
    ) -> list[Message]:
        """Run ABC classification and association rule mining."""
        df = self._to_dataframe(data)
        if df is None or len(df) < 10:
            return [self._make_message(
                MessageType.FINDING,
                "Insufficient data for product analysis",
                {"error": "insufficient_data"},
                confidence=ConfidenceLevel.HIGH,
            )]

        messages = []

        # 1. ABC Analysis
        abc_msg = self._abc_analysis(df, category_col, value_col)
        messages.append(abc_msg)

        # 2. Association Rule Mining (if order data available)
        if order_col in df.columns and product_col in df.columns:
            ar_msg = self._association_mining(df, order_col, product_col)
            if ar_msg:
                messages.append(ar_msg)

        # 3. Cross-reference: combine ABC tiers with association rules
        if self._abc_result and self._association_result:
            cross_msg = self._cross_reference()
            if cross_msg:
                messages.append(cross_msg)

        return messages

    def _abc_analysis(
        self, df: pd.DataFrame, category_col: str, value_col: str
    ) -> Message:
        """Pareto ABC classification."""
        summary = (
            df.groupby(category_col)[value_col]
            .agg(["sum", "count", "mean"])
            .sort_values("sum", ascending=False)
            .reset_index()
        )
        summary.columns = [category_col, "total_value", "transaction_count", "avg_value"]

        total = summary["total_value"].sum()
        summary["pct"] = summary["total_value"] / total
        summary["cum_pct"] = summary["pct"].cumsum()
        summary["abc_tier"] = summary["cum_pct"].apply(self._abc_label)

        tier_counts = summary["abc_tier"].value_counts().to_dict()
        a_cats = summary[summary["abc_tier"] == "A"][category_col].tolist()
        a_pct = round(summary[summary["abc_tier"] == "A"]["pct"].sum() * 100, 1)

        summary_dict = {
            str(row[category_col]): {
                "tier": row["abc_tier"],
                "total_value": round(float(row["total_value"]), 2),
                "transaction_count": int(row["transaction_count"]),
                "avg_value": round(float(row["avg_value"]), 2),
                "pct_of_total": round(float(row["pct"]) * 100, 2),
            }
            for _, row in summary.iterrows()
        }

        self._abc_result = {
            "summary_df": summary,
            "tier_counts": tier_counts,
            "tier_a_categories": a_cats,
        }

        # Gini-style concentration: % of revenue from top 20% categories
        n_top = max(1, len(summary) // 5)
        top_concentration = round(summary.head(n_top)["pct"].sum() * 100, 1)

        return self._make_message(
            MessageType.FINDING,
            f"ABC Analysis: {tier_counts.get('A', 0)} A-tier categories drive "
            f"{a_pct}% of revenue. Top {n_top} categories = {top_concentration}% concentration. "
            f"A-tiers: {', '.join(a_cats[:5])}",
            {
                "abc_summary": summary_dict,
                "tier_counts": {k: int(v) for k, v in tier_counts.items()},
                "top_concentration_pct": top_concentration,
                "n_categories": len(summary),
            },
            confidence=ConfidenceLevel.HIGH,
            evidence=[
                Evidence(
                    method="pareto_abc",
                    statistic=top_concentration / 100,
                    n_samples=len(df),
                )
            ],
        )

    def _association_mining(
        self, df: pd.DataFrame, order_col: str, product_col: str
    ) -> Optional[Message]:
        """FP-Growth association rule mining."""
        # Build transaction baskets
        baskets = (
            df.groupby(order_col)[product_col]
            .apply(lambda x: sorted(set(x)))
            .tolist()
        )

        if len(baskets) < 10:
            return None

        miner = AssociationRuleMiner(
            min_support=self.min_support,
            min_confidence=self.min_confidence,
            min_lift=self.min_lift,
        )
        result = miner.fit(baskets)

        self._association_result = {
            "baskets": baskets,
            "result": result,
        }

        if result.n_rules == 0:
            return self._make_message(
                MessageType.FINDING,
                "Association mining: no rules found above threshold "
                f"(support≥{self.min_support}, confidence≥{self.min_confidence})",
                {"n_baskets": len(baskets), "n_rules": 0},
                confidence=ConfidenceLevel.MEDIUM,
            )

        top_5 = result.top_rules(5, sort_by="lift")
        top_str = "; ".join(r.describe() for r in top_5)

        return self._make_message(
            MessageType.FINDING,
            f"Association mining: {result.n_rules} rules from {len(baskets)} baskets. "
            f"Top rules by lift: {top_str}",
            {
                "n_baskets": result.n_transactions,
                "n_items": result.n_items,
                "n_rules": result.n_rules,
                "top_rules": [
                    {
                        "antecedents": list(r.antecedents),
                        "consequents": list(r.consequents),
                        "lift": r.lift,
                        "confidence": r.confidence,
                        "support": r.support,
                        "zhang": r.zhang,
                    }
                    for r in top_5
                ],
            },
            confidence=ConfidenceLevel.MEDIUM,
            evidence=[
                Evidence(
                    method="fp_growth",
                    statistic=result.n_rules,
                    n_samples=result.n_transactions,
                )
            ],
        )

    def _cross_reference(self) -> Optional[Message]:
        """Combine ABC tiers with association rules to find strategic opportunities."""
        ar = self._association_result
        abc = self._abc_result
        if not ar or not abc:
            return None

        result = ar["result"]
        a_cats = set(abc["tier_a_categories"])

        # Find rules where A-tier products drive purchases of B/C-tier products
        cross_sell_ops = []
        for rule in result.rules:
            ants = set(rule.antecedents)
            cons = set(rule.consequents)
            if any(cat in a_cats for cat in ants) and rule.lift > 1.5:
                cross_sell_ops.append(
                    {
                        "strategy": f"Bundle A-tier '{', '.join(ants)}' with '{', '.join(cons)}'",
                        "lift": rule.lift,
                        "confidence": rule.confidence,
                    }
                )

        if not cross_sell_ops:
            return None

        top_ops = sorted(cross_sell_ops, key=lambda x: x["lift"], reverse=True)[:3]
        op_str = "; ".join(
            f"{op['strategy']} (lift={op['lift']:.2f})" for op in top_ops
        )

        return self._make_message(
            MessageType.FINDING,
            f"Cross-reference opportunities: {op_str}",
            {"opportunities": top_ops},
            confidence=ConfidenceLevel.MEDIUM,
        )

    @staticmethod
    def _abc_label(cum_pct: float) -> str:
        if cum_pct <= 0.70:
            return "A"
        if cum_pct <= 0.95:
            return "B"
        return "C"

    @staticmethod
    def _to_dataframe(data: Any) -> Optional[pd.DataFrame]:
        if isinstance(data, pd.DataFrame):
            return data
        if isinstance(data, dict):
            try:
                return pd.DataFrame(data)
            except Exception:
                return None
        return None
