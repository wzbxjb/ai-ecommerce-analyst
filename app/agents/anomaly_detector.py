"""Anomaly Detection Agent — Isolation Forest + Bayesian Changepoint.

Uses two complementary approaches:
1. Isolation Forest for multivariate outlier detection (cross-sectional)
2. Bayesian Changepoint Detection for structural breaks in time series

Finds anomalies that simple IQR misses: multivariate interactions,
temporal regime shifts, and subtle deviations from normal patterns.
"""

from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from . import (
    BaseAgent,
    AgentContext,
    ConfidenceLevel,
    Evidence,
    Message,
    MessageType,
)
from ..algorithms.changepoint import BayesianChangepointDetector


class AnomalyDetectorAgent(BaseAgent):
    name = "anomaly_detector"
    description = "Multi-method anomaly detection: Isolation Forest + Bayesian changepoint"

    def __init__(
        self,
        contamination: float = 0.05,
        n_estimators: int = 200,
        changepoint_hazard: float = 0.02,
        changepoint_threshold: float = 0.25,
    ):
        super().__init__()
        self.contamination = contamination
        self.n_estimators = n_estimators
        self.changepoint_hazard = changepoint_hazard
        self.changepoint_threshold = changepoint_threshold
        self._if_result: Optional[dict] = None
        self._cp_result: Optional[dict] = None

    def analyze(
        self,
        data: Any,
        context: AgentContext,
        date_col: str = "order_date",
        amount_col: str = "amount",
        **kwargs,
    ) -> list[Message]:
        """Detect anomalies using both cross-sectional and temporal methods."""
        df = self._to_dataframe(data)
        if df is None or len(df) < 20:
            return [self._make_message(
                MessageType.FINDING,
                "Insufficient data for anomaly detection (need >= 20 rows)",
                {"n_rows": len(df) if df is not None else 0},
                confidence=ConfidenceLevel.HIGH,
            )]

        messages = []

        # 1. Isolation Forest (cross-sectional)
        if_msg = self._isolation_forest_anomalies(df)
        messages.append(if_msg)

        # 2. Bayesian Changepoint Detection (temporal)
        if date_col in df.columns and amount_col in df.columns:
            cp_msg = self._bayesian_changepoint(df, date_col, amount_col)
            if cp_msg:
                messages.append(cp_msg)

        # 3. Synthesize: find points flagged by BOTH methods (high confidence)
        if self._if_result and self._cp_result:
            synth_msg = self._synthesize()
            if synth_msg:
                messages.append(synth_msg)

        return messages

    def _isolation_forest_anomalies(self, df: pd.DataFrame) -> Message:
        """Run Isolation Forest on all numeric columns."""
        numeric_df = df.select_dtypes(include=["number"])
        if numeric_df.shape[1] < 2:
            return self._make_message(
                MessageType.FINDING,
                "Need >= 2 numeric columns for multivariate anomaly detection",
                {"n_numeric_cols": numeric_df.shape[1]},
                confidence=ConfidenceLevel.HIGH,
            )

        # Drop rows with NaN
        clean = numeric_df.dropna()
        if len(clean) < 20:
            return self._make_message(
                MessageType.FINDING,
                "Insufficient clean numeric rows for anomaly detection",
                {"n_clean_rows": len(clean)},
                confidence=ConfidenceLevel.HIGH,
            )

        scaler = StandardScaler()
        X = scaler.fit_transform(clean)

        # Auto-tune contamination: use provided value, validate against data size
        contam = max(0.01, min(self.contamination, 0.1))

        iso = IsolationForest(
            n_estimators=self.n_estimators,
            contamination=contam,
            random_state=42,
            n_jobs=-1,
        )
        y_pred = iso.fit_predict(X)

        n_anomalies = int((y_pred == -1).sum())
        pct_anomalies = round(n_anomalies / len(X) * 100, 2)

        # Get anomaly scores
        scores = iso.decision_function(X)
        anomaly_scores = scores[y_pred == -1]
        avg_score = float(np.mean(anomaly_scores)) if len(anomaly_scores) > 0 else 0

        # Feature importance via mean deviation of anomalies from normal
        normal_mask = y_pred == 1
        normal_center = X[normal_mask].mean(axis=0)
        anomaly_deviation = {}
        if n_anomalies > 0:
            anomaly_center = X[y_pred == -1].mean(axis=0)
            deviation = np.abs(anomaly_center - normal_center)
            top_deviated = np.argsort(-deviation)[:5]
            anomaly_deviation = {
                clean.columns[i]: round(float(deviation[i]), 3)
                for i in top_deviated
            }

        self._if_result = {
            "n_anomalies": n_anomalies,
            "pct_anomalies": pct_anomalies,
            "avg_anomaly_score": avg_score,
            "anomaly_indices": np.where(y_pred == -1)[0].tolist(),
            "anomaly_scores": scores.tolist(),
            "feature_deviation": anomaly_deviation,
        }

        severity = "high" if pct_anomalies > 10 else ("moderate" if pct_anomalies > 3 else "low")

        return self._make_message(
            MessageType.FINDING,
            f"Isolation Forest: {n_anomalies} anomalies ({pct_anomalies}%) — "
            f"{severity} severity. Top deviated features: {anomaly_deviation}",
            {
                "method": "Isolation Forest",
                "n_estimators": self.n_estimators,
                "contamination_used": contam,
                "n_anomalies": n_anomalies,
                "pct_anomalies": pct_anomalies,
                "feature_deviation": anomaly_deviation,
                "severity": severity,
            },
            confidence=ConfidenceLevel.MEDIUM if n_anomalies > 3 else ConfidenceLevel.LOW,
            evidence=[
                Evidence(
                    method="isolation_forest",
                    statistic=n_anomalies,
                    n_samples=len(clean),
                )
            ],
        )

    def _bayesian_changepoint(
        self, df: pd.DataFrame, date_col: str, amount_col: str
    ) -> Optional[Message]:
        """Detect structural breaks in daily revenue time series."""
        try:
            df = df.copy()
            df[date_col] = pd.to_datetime(df[date_col])
            daily = df.groupby(df[date_col].dt.date)[amount_col].sum().sort_index()
        except Exception:
            return None

        if len(daily) < 10:
            return None

        values = daily.values.astype(np.float64)
        dates = [str(d) for d in daily.index]

        detector = BayesianChangepointDetector(
            hazard_rate=self.changepoint_hazard,
            threshold=self.changepoint_threshold,
            min_segment_length=3,
        )
        result = detector.detect(values, dates=dates)

        self._cp_result = {
            "n_changepoints": result.n_changepoints,
            "changepoint_dates": [dates[i] for i in result.changepoints],
            "segments": result.segments,
            "changepoint_probs": result.changepoint_probs.tolist(),
        }

        if result.n_changepoints == 0:
            return self._make_message(
                MessageType.FINDING,
                "Bayesian changepoint: no structural breaks detected — "
                "time series appears stable.",
                {"method": "Bayesian Online Changepoint Detection"},
                confidence=ConfidenceLevel.MEDIUM,
            )

        cp_dates = self._cp_result["changepoint_dates"]
        seg_descs = []
        for seg in result.segments:
            seg_descs.append(
                f"{seg['start_idx']}-{seg['end_idx']}: μ={seg['mean']:.0f}, "
                f"σ={seg['std']:.0f}"
            )

        return self._make_message(
            MessageType.FINDING,
            f"Bayesian changepoint: {result.n_changepoints} structural breaks "
            f"at dates {cp_dates}. Regime segments: {'; '.join(seg_descs)}",
            {
                "method": "Bayesian Online Changepoint Detection",
                "n_changepoints": result.n_changepoints,
                "changepoint_dates": cp_dates,
                "segments": self._cp_result["segments"],
                "hazard_rate": self.changepoint_hazard,
            },
            confidence=ConfidenceLevel.MEDIUM,
            evidence=[
                Evidence(
                    method="bayesian_changepoint",
                    statistic=result.n_changepoints,
                    n_samples=len(values),
                )
            ],
        )

    def _synthesize(self) -> Optional[Message]:
        """Synthesize findings from both methods."""
        if not self._if_result or not self._cp_result:
            return None

        if_anomalies = self._if_result.get("n_anomalies", 0)
        cp_breaks = self._cp_result.get("n_changepoints", 0)

        if if_anomalies == 0 and cp_breaks == 0:
            return self._make_message(
                MessageType.FINDING,
                "Synthesis: Both methods agree — no significant anomalies detected. "
                "Data quality appears normal.",
                {"consensus": "clean"},
                confidence=ConfidenceLevel.HIGH,
            )

        if cp_breaks > 0 and if_anomalies > 0:
            return self._make_message(
                MessageType.FINDING,
                f"Synthesis: {if_anomalies} cross-sectional anomalies AND "
                f"{cp_breaks} temporal changepoints — HIGH CONFIDENCE that "
                f"anomalies are structural (not noise). Investigate changepoint "
                f"dates for root cause.",
                {"consensus": "high_confidence", "agreement": True},
                confidence=ConfidenceLevel.HIGH,
            )

        return self._make_message(
            MessageType.FINDING,
            f"Synthesis: {if_anomalies} cross-sectional anomalies vs {cp_breaks} "
            f"temporal breaks — partial agreement. Cross-sectional anomalies may "
            f"be noise if no temporal structure detected.",
            {"consensus": "partial"},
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
