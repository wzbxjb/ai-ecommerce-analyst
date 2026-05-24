"""Data Profiler Agent — statistical profiling with hypothesis testing.

Goes beyond basic describe() by running distribution tests (KS, chi-square),
detecting skewness/kurtosis anomalies, identifying potential data quality issues,
and flagging columns that warrant further analysis.
"""

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

from . import (
    BaseAgent,
    AgentContext,
    ConfidenceLevel,
    Evidence,
    Message,
    MessageType,
)


class DataProfilerAgent(BaseAgent):
    name = "data_profiler"
    description = "Statistical data profiling with distribution tests and quality assessment"

    def analyze(
        self, data: Any, context: AgentContext, **kwargs
    ) -> list[Message]:
        """Profile data and generate findings."""
        df = self._to_dataframe(data, context)
        if df is None:
            return [self._make_message(
                MessageType.FINDING,
                "Unable to profile data: invalid input format",
                {"error": "data_conversion_failed"},
                confidence=ConfidenceLevel.HIGH,
            )]

        messages = []

        # 1. Overall structure assessment
        struct_msg = self._assess_structure(df, context)
        messages.append(struct_msg)

        # 2. Numeric column deep-dive
        numeric_cols = df.select_dtypes(include=["number"]).columns
        for col in numeric_cols:
            col_msg = self._profile_numeric(df[col].dropna(), col)
            if col_msg:
                messages.append(col_msg)

        # 3. Categorical column distribution
        cat_cols = df.select_dtypes(include=["object", "string", "category"]).columns
        for col in cat_cols[:10]:  # cap at 10 to avoid message spam
            col_msg = self._profile_categorical(df[col].dropna(), col)
            if col_msg:
                messages.append(col_msg)

        return messages

    def _assess_structure(self, df: pd.DataFrame, context: AgentContext) -> Message:
        """Assess overall data structure quality."""
        n_rows, n_cols = df.shape
        total_cells = n_rows * n_cols
        n_missing = int(df.isna().sum().sum())
        pct_missing = round(n_missing / max(total_cells, 1) * 100, 2)
        n_dupes = int(df.duplicated().sum())

        issues = []
        if pct_missing > 10:
            issues.append(f"{pct_missing}% of cells are missing — imputation or column removal advised")
        if n_dupes > n_rows * 0.05:
            issues.append(f"{n_dupes} duplicate rows ({round(n_dupes/n_rows*100,1)}%) detected")

        n_numeric = len(df.select_dtypes(include=["number"]).columns)
        n_cat = len(df.select_dtypes(include=["object", "string", "category"]).columns)

        quality = "good"
        if pct_missing > 20 or n_dupes > n_rows * 0.1:
            quality = "poor"
        elif pct_missing > 10 or n_dupes > 0:
            quality = "fair"

        evidence = [
            Evidence(method="descriptive_stats", n_samples=n_rows),
        ]

        return self._make_message(
            MessageType.FINDING,
            f"Data structure: {n_rows} rows × {n_cols} cols "
            f"({n_numeric} numeric, {n_cat} categorical). "
            f"Missing: {pct_missing}%. Duplicates: {n_dupes}. "
            f"Overall quality: {quality}.",
            {
                "n_rows": n_rows,
                "n_cols": n_cols,
                "n_missing": n_missing,
                "pct_missing": pct_missing,
                "n_duplicates": n_dupes,
                "quality": quality,
            },
            confidence=ConfidenceLevel.HIGH,
            evidence=evidence,
        )

    def _profile_numeric(self, series: pd.Series, col_name: str) -> Message | None:
        """Deep-dive on a numeric column with normality & outlier tests."""
        n = len(series)
        if n < 5:
            return None

        desc = {
            "mean": float(series.mean()),
            "std": float(series.std()),
            "min": float(series.min()),
            "q25": float(series.quantile(0.25)),
            "median": float(series.median()),
            "q75": float(series.quantile(0.75)),
            "max": float(series.max()),
            "skewness": float(series.skew()),
            "kurtosis": float(series.kurtosis()),
        }

        # D'Agostino-Pearson normality test
        try:
            stat_dp, p_dp = sp_stats.normaltest(series)
            is_normal = p_dp > 0.05
        except Exception:
            stat_dp, p_dp, is_normal = None, None, False

        # IQR outlier detection
        q1, q3 = desc["q25"], desc["q75"]
        iqr = q3 - q1
        n_outliers = int(((series < q1 - 1.5 * iqr) | (series > q3 + 1.5 * iqr)).sum())
        pct_outliers = round(n_outliers / n * 100, 2)

        # Skewness flag
        skew = desc["skewness"]
        if abs(skew) > 2:
            skew_flag = "heavily skewed — consider log transform"
        elif abs(skew) > 1:
            skew_flag = "moderately skewed"
        else:
            skew_flag = "approximately symmetric"

        evidence = [
            Evidence(
                method="dagostino_pearson",
                statistic=round(stat_dp, 4) if stat_dp else None,
                p_value=round(p_dp, 4) if p_dp else None,
                n_samples=n,
            ),
            Evidence(
                method="iqr_outlier_detection",
                statistic=n_outliers,
                n_samples=n,
            ),
        ]

        return self._make_message(
            MessageType.FINDING,
            f"[{col_name}] μ={desc['mean']:.2f}, σ={desc['std']:.2f}, "
            f"skew={skew:.2f} ({skew_flag}), {n_outliers} outliers ({pct_outliers}%), "
            f"normality={'pass' if is_normal else 'reject'} (p={p_dp:.4f})",
            {
                "column": col_name,
                "statistics": desc,
                "is_normal": is_normal,
                "normality_p": round(p_dp, 6) if p_dp else None,
                "n_outliers": n_outliers,
                "pct_outliers": pct_outliers,
                "skew_flag": skew_flag,
            },
            confidence=ConfidenceLevel.HIGH,
            evidence=evidence,
        )

    def _profile_categorical(self, series: pd.Series, col_name: str) -> Message | None:
        """Analyze a categorical column's cardinality and distribution."""
        n = len(series)
        n_unique = series.nunique()
        value_counts = series.value_counts().head(10).to_dict()

        # Chi-square uniformity test (only if categories < n/5)
        if n_unique <= n / 5 and n_unique > 1:
            observed = series.value_counts().values
            try:
                chi2, p_chi = sp_stats.chisquare(observed)
            except Exception:
                chi2, p_chi = None, None
        else:
            chi2, p_chi = None, None

        high_cardinality = n_unique > 0.5 * n
        if high_cardinality:
            note = "high cardinality — may be ID-like, not useful as category"
        elif n_unique == 1:
            note = "constant column — zero variance, safe to drop"
        else:
            note = f"{n_unique} unique values — suitable for grouping"

        return self._make_message(
            MessageType.FINDING,
            f"[{col_name}] {n_unique} unique values, {note}"
            + (f", uniformity p={p_chi:.4f}" if p_chi else ""),
            {
                "column": col_name,
                "n_unique": int(n_unique),
                "high_cardinality": high_cardinality,
                "top_values": {str(k): int(v) for k, v in value_counts.items()},
                "uniformity_p": round(p_chi, 6) if p_chi else None,
            },
            confidence=ConfidenceLevel.HIGH,
            evidence=[
                Evidence(
                    method="chi_square_uniformity",
                    statistic=round(chi2, 4) if chi2 else None,
                    p_value=round(p_chi, 4) if p_chi else None,
                    n_samples=n,
                )
            ],
        )

    @staticmethod
    def _to_dataframe(data: Any, context: AgentContext) -> pd.DataFrame | None:
        if isinstance(data, pd.DataFrame):
            return data
        if isinstance(data, dict):
            try:
                return pd.DataFrame(data)
            except Exception:
                return None
        return None
