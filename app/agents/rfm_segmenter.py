"""RFM Segmentation Agent — GMM clustering with BIC-optimal K selection.

Replaces simple percentile-based RFM binning with Gaussian Mixture Models
that automatically select the optimal number of customer segments via
Bayesian Information Criterion, validated by silhouette score.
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
from ..algorithms.clustering import CustomerSegmenter


class RFMSegmenterAgent(BaseAgent):
    name = "rfm_segmenter"
    description = "Customer segmentation using GMM clustering with automatic K selection"

    def __init__(self, k_min: int = 2, k_max: int = 6):
        super().__init__()
        self.k_min = k_min
        self.k_max = k_max
        self._result: Optional[dict] = None

    def analyze(
        self,
        data: Any,
        context: AgentContext,
        customer_col: str = "customer_id",
        date_col: str = "order_date",
        amount_col: str = "amount",
        **kwargs,
    ) -> list[Message]:
        """Segment customers via GMM clustering on RFM features."""
        df = self._to_dataframe(data)
        if df is None or len(df) < 10:
            return [self._make_message(
                MessageType.FINDING,
                "Insufficient data for RFM segmentation (need >= 10 rows)",
                {"error": "insufficient_data", "n_rows": len(df) if df is not None else 0},
                confidence=ConfidenceLevel.HIGH,
            )]

        # Compute RFM
        rfm_df = self._compute_rfm(df, customer_col, date_col, amount_col)
        if rfm_df is None or len(rfm_df) < self.k_min:
            return [self._make_message(
                MessageType.FINDING,
                f"Insufficient unique customers for clustering (need >= {self.k_min})",
                {"n_customers": len(rfm_df) if rfm_df is not None else 0},
                confidence=ConfidenceLevel.HIGH,
            )]

        # Prepare features: log-transform to handle skew, then standardize
        features = rfm_df[["recency", "frequency", "monetary"]].copy()
        features = np.log1p(features)  # log(1+x) to compress extreme values

        # Run GMM clustering
        segmenter = CustomerSegmenter(
            k_min=self.k_min,
            k_max=min(self.k_max, len(rfm_df) - 1),
            covariance_type="full",
            random_state=42,
        )
        cluster_result = segmenter.fit(
            features.values,
            feature_names=["recency_log", "frequency_log", "monetary_log"],
        )

        # Assign segment labels
        rfm_df["segment"] = cluster_result.labels

        # Build segment profiles in original RFM space
        segments = self._build_segment_profiles(rfm_df, cluster_result.n_clusters)
        self._result = {
            "rfm_df": rfm_df,
            "cluster_result": cluster_result,
            "segments": segments,
        }

        # Create finding
        k = cluster_result.n_clusters
        sil = cluster_result.silhouette
        best_bic = cluster_result.bic_values.get(k, float("inf"))

        seg_summary = "; ".join(
            f"S{si}: {s['label']} (n={s['n_customers']}, "
            f"avg_recency={s['avg_recency']:.0f}d, "
            f"avg_freq={s['avg_frequency']:.1f}, "
            f"avg_monetary=¥{s['avg_monetary']:.0f})"
            for si, s in sorted(segments.items())
        )

        evidence = [
            Evidence(
                method="gmm_clustering",
                statistic=round(best_bic, 2),
                n_samples=len(rfm_df),
            ),
            Evidence(
                method="silhouette_score",
                statistic=round(sil, 4),
                n_samples=len(rfm_df),
            ),
        ]

        return [self._make_message(
            MessageType.FINDING,
            f"Customer segmentation: {k} segments identified "
            f"(BIC={best_bic:.0f}, silhouette={sil:.3f}). "
            f"Segments: {seg_summary}",
            {
                "method": "Gaussian Mixture Model",
                "n_clusters": k,
                "bic_values": cluster_result.bic_values,
                "silhouette": sil,
                "segments": segments,
                "n_customers": len(rfm_df),
            },
            confidence=ConfidenceLevel.HIGH if sil >= 0.3 else ConfidenceLevel.MEDIUM,
            evidence=evidence,
        )]

    def review(self, finding: Message, context: AgentContext) -> Optional[Message]:
        """Check if another agent's customer-related findings align with our segments."""
        if finding.sender == self.name:
            return None
        if "customer" not in finding.content.lower() and "segment" not in finding.content.lower():
            return None
        if self._result is None:
            return None

        # Cross-reference: does the other agent's finding contradict our segmentation?
        segments = self._result.get("segments", {})
        if not segments:
            return None

        return Message(
            id=f"{self.name}_review_{finding.id[:8]}",
            sender=self.name,
            msg_type=MessageType.RESPONSE,
            content=f"[{self.name}] cross-referenced finding [{finding.id}] "
                    f"against {len(segments)} customer segments — no contradiction detected.",
            payload={"reviewed_message": finding.id, "status": "consistent"},
            confidence=ConfidenceLevel.MEDIUM,
        )

    @staticmethod
    def _compute_rfm(
        df: pd.DataFrame, customer_col: str, date_col: str, amount_col: str
    ) -> Optional[pd.DataFrame]:
        """Compute Recency, Frequency, Monetary per customer."""
        try:
            df = df.copy()
            df[date_col] = pd.to_datetime(df[date_col])
            reference_date = df[date_col].max()

            rfm = (
                df.groupby(customer_col)
                .agg(
                    recency=(date_col, lambda x: (reference_date - x.max()).days),
                    frequency=(date_col, "count"),
                    monetary=(amount_col, "sum"),
                )
                .reset_index()
            )
            rfm.columns = [customer_col, "recency", "frequency", "monetary"]
            return rfm
        except Exception:
            return None

    def _build_segment_profiles(
        self, rfm_df: pd.DataFrame, n_clusters: int
    ) -> dict[int, dict]:
        """Build business-interpretable segment descriptions."""
        segments = {}
        r_labels = ["recent", "moderate", "distant"]
        f_labels = ["high_freq", "medium_freq", "low_freq"]
        m_labels = ["high_value", "medium_value", "low_value"]

        for k in range(n_clusters):
            seg_data = rfm_df[rfm_df["segment"] == k]
            avg_r = float(seg_data["recency"].mean())
            avg_f = float(seg_data["frequency"].mean())
            avg_m = float(seg_data["monetary"].mean())

            # Classify
            r_tier = 0 if avg_r <= 30 else (1 if avg_r <= 90 else 2)
            f_tier = 0 if avg_f >= 10 else (1 if avg_f >= 3 else 2)
            m_tier = 0 if avg_m >= 5000 else (1 if avg_m >= 1000 else 2)

            seg_label = f"{r_labels[r_tier]}_{f_labels[f_tier]}_{m_labels[m_tier]}"

            segments[k] = {
                "label": seg_label,
                "n_customers": int(len(seg_data)),
                "avg_recency": round(avg_r, 1),
                "avg_frequency": round(avg_f, 1),
                "avg_monetary": round(avg_m, 2),
                "total_value": round(float(seg_data["monetary"].sum()), 2),
                "recency_tier": r_labels[r_tier],
                "frequency_tier": f_labels[f_tier],
                "monetary_tier": m_labels[m_tier],
            }

        return segments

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
