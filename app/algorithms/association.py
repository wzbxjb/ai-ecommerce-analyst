"""FP-Growth association rule mining for product bundling recommendations.

Discovers frequent itemsets and generates association rules with
lift, confidence, conviction, and Zhang's metric for cross-selling
and product bundle strategy.
"""

from dataclasses import dataclass, field
from itertools import combinations
from typing import Optional

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import fpgrowth, association_rules


@dataclass
class Rule:
    """A single association rule."""

    antecedents: frozenset
    consequents: frozenset
    support: float
    confidence: float
    lift: float
    conviction: float
    zhang: float  # Zhang's metric: [-1, 1], 1 = strong positive association

    def describe(self) -> str:
        ant = ", ".join(sorted(self.antecedents))
        con = ", ".join(sorted(self.consequents))
        return (
            f"{{{ant}}} → {{{con}}} | "
            f"supp={self.support:.4f} conf={self.confidence:.3f} "
            f"lift={self.lift:.2f} conv={self.conviction:.2f} zhang={self.zhang:.3f}"
        )


@dataclass
class AssociationResult:
    """Container for association mining output."""

    n_transactions: int
    n_items: int
    frequent_itemsets: pd.DataFrame
    rules: list[Rule]
    n_rules: int

    def top_rules(self, n: int = 10, sort_by: str = "lift") -> list[Rule]:
        """Return top N rules sorted by a metric."""
        valid = {"lift", "confidence", "conviction", "zhang", "support"}
        if sort_by not in valid:
            raise ValueError(f"sort_by must be one of {valid}")
        return sorted(self.rules, key=lambda r: getattr(r, sort_by), reverse=True)[:n]

    def summary(self) -> str:
        lines = [
            f"Transactions: {self.n_transactions}",
            f"Unique items: {self.n_items}",
            f"Rules discovered: {self.n_rules}",
        ]
        if self.rules:
            lifts = [r.lift for r in self.rules]
            lines.append(
                f"Lift range: [{min(lifts):.2f}, {max(lifts):.2f}] "
                f"(median={np.median(lifts):.2f})"
            )
        return "\n".join(lines)


class AssociationRuleMiner:
    """FP-Growth based association rule miner.

    Converts transactional data to one-hot encoded basket format,
    runs FP-Growth for frequent itemset discovery, then generates
    association rules with multiple interest metrics.
    """

    def __init__(
        self,
        min_support: float = 0.01,
        min_confidence: float = 0.5,
        min_lift: float = 1.0,
        max_antecedent_len: int = 3,
        max_consequent_len: int = 1,
    ):
        if not 0 < min_support <= 1:
            raise ValueError(f"min_support must be in (0,1], got {min_support}")
        if not 0 < min_confidence <= 1:
            raise ValueError(f"min_confidence must be in (0,1], got {min_confidence}")

        self.min_support = min_support
        self.min_confidence = min_confidence
        self.min_lift = min_lift
        self.max_antecedent_len = max_antecedent_len
        self.max_consequent_len = max_consequent_len

    def fit(self, transactions: list[list[str]]) -> AssociationResult:
        """Mine association rules from a list of transactions.

        Args:
            transactions: List of baskets, each a list of item strings.
                          e.g. [["A","B"], ["A","C"], ["A","B","C"]]

        Returns:
            AssociationResult with frequent itemsets and rules.
        """
        if not transactions:
            return AssociationResult(
                n_transactions=0,
                n_items=0,
                frequent_itemsets=pd.DataFrame(),
                rules=[],
                n_rules=0,
            )

        n_transactions = len(transactions)

        # Build one-hot encoded DataFrame
        all_items = sorted(set(item for basket in transactions for item in basket))
        item_to_idx = {item: i for i, item in enumerate(all_items)}

        rows = []
        for basket in transactions:
            row = np.zeros(len(all_items), dtype=bool)
            for item in basket:
                row[item_to_idx[item]] = True
            rows.append(row)

        basket_df = pd.DataFrame(rows, columns=all_items)

        # FP-Growth
        freq_itemsets = fpgrowth(
            basket_df,
            min_support=self.min_support,
            use_colnames=True,
            max_len=self.max_antecedent_len + self.max_consequent_len,
        )

        if freq_itemsets.empty:
            return AssociationResult(
                n_transactions=n_transactions,
                n_items=len(all_items),
                frequent_itemsets=freq_itemsets,
                rules=[],
                n_rules=0,
            )

        # Generate rules
        try:
            rules_df = association_rules(
                freq_itemsets,
                metric="confidence",
                min_threshold=self.min_confidence,
            )
        except (ValueError, KeyError):
            return AssociationResult(
                n_transactions=n_transactions,
                n_items=len(all_items),
                frequent_itemsets=freq_itemsets,
                rules=[],
                n_rules=0,
            )

        if rules_df.empty:
            return AssociationResult(
                n_transactions=n_transactions,
                n_items=len(all_items),
                frequent_itemsets=freq_itemsets,
                rules=[],
                n_rules=0,
            )

        # Apply filters
        rules_df = rules_df[rules_df["lift"] >= self.min_lift]
        rules_df = rules_df[
            (rules_df["antecedents"].apply(len) <= self.max_antecedent_len)
            & (rules_df["consequents"].apply(len) <= self.max_consequent_len)
        ]

        rules = []
        for _, row in rules_df.iterrows():
            conviction = row.get("conviction", float("inf"))
            if conviction == float("inf") or np.isinf(conviction):
                conviction = 999.0

            # Zhang's metric
            ant_support = row["antecedent support"]
            con_support = row["consequent support"]
            joint = row["support"]
            num = joint - ant_support * con_support
            denom = max(ant_support * (1 - con_support), 1e-10)
            zhang = num / denom

            rules.append(
                Rule(
                    antecedents=frozenset(row["antecedents"]),
                    consequents=frozenset(row["consequents"]),
                    support=round(float(row["support"]), 6),
                    confidence=round(float(row["confidence"]), 4),
                    lift=round(float(row["lift"]), 3),
                    conviction=round(float(conviction), 2),
                    zhang=round(float(zhang), 4),
                )
            )

        return AssociationResult(
            n_transactions=n_transactions,
            n_items=len(all_items),
            frequent_itemsets=freq_itemsets,
            rules=sorted(rules, key=lambda r: r.lift, reverse=True),
            n_rules=len(rules),
        )
