"""Causal Analyst Agent — root-cause reasoning via DoWhy causal inference.

When the Anomaly Detector flags a problem (e.g. "sales dropped on date X"),
this agent attempts to identify the CAUSE using causal graph modeling:
- Did a price change cause the drop?
- Is it a seasonal/calendar effect?
- Is a specific channel underperforming?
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
from ..algorithms.causal_engine import CausalInferenceEngine


class CausalAnalystAgent(BaseAgent):
    name = "causal_analyst"
    description = "Root-cause analysis via DoWhy causal inference"

    def analyze(
        self,
        data: Any,
        context: AgentContext,
        date_col: str = "order_date",
        amount_col: str = "amount",
        category_col: str = "category",
        channel_col: str = "channel",
        **kwargs,
    ) -> list[Message]:
        """Attempt causal analysis on flagged anomalies."""
        df = self._to_dataframe(data)
        if df is None or len(df) < 50:
            return [self._make_message(
                MessageType.FINDING,
                "Insufficient data for causal analysis (need >= 50 rows)",
                {"n_rows": len(df) if df is not None else 0},
                confidence=ConfidenceLevel.HIGH,
            )]

        messages = []

        # 1. Time-based causal analysis: did a temporal shift cause change?
        time_msg = self._temporal_causal(df, date_col, amount_col)
        if time_msg:
            messages.append(time_msg)

        # 2. Channel-based: does channel choice causally affect order value?
        if channel_col in df.columns:
            ch_msg = self._channel_causal(df, channel_col, amount_col)
            if ch_msg:
                messages.append(ch_msg)

        # 3. Category-based: does product category affect purchase amount?
        if category_col in df.columns:
            cat_msg = self._category_effect(df, category_col, amount_col)
            if cat_msg:
                messages.append(cat_msg)

        return messages

    def _temporal_causal(
        self, df: pd.DataFrame, date_col: str, amount_col: str
    ) -> Optional[Message]:
        """Test whether date affects order amount (proxy for temporal changes)."""
        try:
            df = df.copy()
            df[date_col] = pd.to_datetime(df[date_col])

            # Create binary treatment: "after median date" = 1
            median_date = df[date_col].median()
            df["time_period"] = (df[date_col] > median_date).astype(int)

            # Common causes: day of week, month
            df["day_of_week"] = df[date_col].dt.dayofweek
            df["month"] = df[date_col].dt.month

            engine = CausalInferenceEngine()
            result = engine.estimate_effect(
                data=df,
                treatment="time_period",
                outcome=amount_col,
                common_causes=["day_of_week", "month"],
            )

            return self._make_message(
                MessageType.FINDING,
                result.summarize(),
                {
                    "treatment": "time_period",
                    "outcome": amount_col,
                    "estimate": result.estimate,
                    "ci_lower": result.ci_lower,
                    "ci_upper": result.ci_upper,
                    "is_significant": result.is_significant,
                    "method": result.method,
                },
                confidence=ConfidenceLevel.MEDIUM if result.is_significant else ConfidenceLevel.LOW,
                evidence=[
                    Evidence(
                        method="causal_inference_backdoor",
                        statistic=round(result.estimate, 4),
                        n_samples=len(df),
                    )
                ],
            )
        except Exception as e:
            return self._make_message(
                MessageType.FINDING,
                f"Temporal causal analysis failed: {e}",
                {"error": str(e)},
                confidence=ConfidenceLevel.SPECULATIVE,
            )

    def _channel_causal(
        self, df: pd.DataFrame, channel_col: str, amount_col: str
    ) -> Optional[Message]:
        """Compare causal effect of top 2 channels on order amount."""
        try:
            top_channels = df[channel_col].value_counts().head(2).index.tolist()
            if len(top_channels) < 2:
                return None

            ch_df = df[df[channel_col].isin(top_channels)].copy()
            ch_df["channel_binary"] = (ch_df[channel_col] == top_channels[0]).astype(int)

            engine = CausalInferenceEngine()
            result = engine.estimate_effect(
                data=ch_df,
                treatment="channel_binary",
                outcome=amount_col,
                common_causes=[],
            )

            return self._make_message(
                MessageType.FINDING,
                f"Channel effect ({top_channels[0]} vs {top_channels[1]}): "
                f"{result.summarize()}",
                {
                    "treatment": f"channel={top_channels[0]}",
                    "outcome": amount_col,
                    "estimate": result.estimate,
                    "is_significant": result.is_significant,
                },
                confidence=ConfidenceLevel.MEDIUM if result.is_significant else ConfidenceLevel.LOW,
                evidence=[
                    Evidence(
                        method="causal_inference_backdoor",
                        statistic=round(result.estimate, 4),
                        n_samples=len(ch_df),
                    )
                ],
            )
        except Exception as e:
            return None

    def _category_effect(
        self, df: pd.DataFrame, category_col: str, amount_col: str
    ) -> Optional[Message]:
        """Estimate effect of top category on purchase amount."""
        try:
            top_cat = df[category_col].value_counts().index[0]
            df["is_top_category"] = (df[category_col] == top_cat).astype(int)

            engine = CausalInferenceEngine()
            result = engine.estimate_effect(
                data=df,
                treatment="is_top_category",
                outcome=amount_col,
                common_causes=[],
            )

            return self._make_message(
                MessageType.FINDING,
                f"Category effect ({top_cat} vs others): {result.summarize()}",
                {
                    "top_category": top_cat,
                    "estimate": result.estimate,
                    "is_significant": result.is_significant,
                },
                confidence=ConfidenceLevel.MEDIUM if result.is_significant else ConfidenceLevel.LOW,
                evidence=[
                    Evidence(
                        method="causal_inference_backdoor",
                        statistic=round(result.estimate, 4),
                        n_samples=len(df),
                    )
                ],
            )
        except Exception:
            return None

    def review(self, finding: Message, context: AgentContext) -> Optional[Message]:
        """Review anomaly detector findings — can we find a cause?"""
        if finding.sender != "anomaly_detector":
            return None
        if "anomal" not in finding.content.lower() and "changepoint" not in finding.content.lower():
            return None

        return Message(
            id=f"{self.name}_review_{finding.id[:8]}",
            sender=self.name,
            msg_type=MessageType.RESPONSE,
            content=(
                f"[{self.name}] received anomaly alert from [{finding.sender}]. "
                f"Causal analysis should be triggered on the identified changepoint "
                f"dates to determine root cause. Run with date-filtered data."
            ),
            payload={"reviewed_message": finding.id, "recommendation": "run_causal_on_changepoint_dates"},
            confidence=ConfidenceLevel.MEDIUM,
        )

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
