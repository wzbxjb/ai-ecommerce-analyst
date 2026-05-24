"""DuckDB-powered data processor for e-commerce transaction analysis.

Handles CSV/Excel ingestion, schema inference, statistical profiling,
and prepares structured payloads for downstream Dify agents.
"""

import json
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd


class DataProcessor:
    """Lightweight OLAP engine wrapping DuckDB for local data analysis."""

    def __init__(self, db_path: str = ":memory:"):
        self.conn = duckdb.connect(db_path)
        self.conn.execute("INSTALL httpfs; LOAD httpfs;")

    def load_file(self, file_path: str) -> pd.DataFrame:
        """Load CSV or Excel into DuckDB, return as DataFrame."""
        path = Path(file_path)
        suffix = path.suffix.lower()

        if suffix == ".csv":
            # Auto-detect encoding
            for enc in ["utf-8", "gbk", "gb2312", "latin-1"]:
                try:
                    df = pd.read_csv(file_path, encoding=enc)
                    break
                except UnicodeDecodeError:
                    continue
            else:
                df = pd.read_csv(file_path, encoding="utf-8", errors="replace")
        elif suffix in (".xlsx", ".xls"):
            df = pd.read_excel(file_path)
        else:
            raise ValueError(f"Unsupported format: {suffix}. Use CSV or Excel.")

        self.conn.register("raw_data", df)
        return df

    def get_schema_profile(self, df: pd.DataFrame) -> dict[str, Any]:
        """Generate schema detection and column profiling results."""
        columns = []
        for col in df.columns:
            dtype = str(df[col].dtype)
            col_type = self._classify_column(df[col])
            columns.append(
                {
                    "name": col,
                    "dtype": dtype,
                    "inferred_type": col_type,
                    "null_count": int(df[col].isna().sum()),
                    "null_pct": round(df[col].isna().mean() * 100, 2),
                    "unique_values": int(df[col].nunique()),
                    "sample_values": df[col].dropna().head(5).tolist(),
                }
            )

        return {
            "total_rows": len(df),
            "total_columns": len(df.columns),
            "total_cells": df.size,
            "memory_usage_mb": round(df.memory_usage(deep=True).sum() / 1024**2, 2),
            "columns": columns,
        }

    def get_numeric_stats(self, df: pd.DataFrame) -> list[dict[str, Any]]:
        """Compute descriptive statistics for numeric columns."""
        numeric_cols = df.select_dtypes(include=["number"]).columns
        stats = []
        for col in numeric_cols:
            series = df[col].dropna()
            if len(series) == 0:
                continue
            stats.append(
                {
                    "column": col,
                    "count": int(series.count()),
                    "mean": round(float(series.mean()), 2),
                    "std": round(float(series.std()), 2),
                    "min": round(float(series.min()), 2),
                    "q25": round(float(series.quantile(0.25)), 2),
                    "median": round(float(series.median()), 2),
                    "q75": round(float(series.quantile(0.75)), 2),
                    "max": round(float(series.max()), 2),
                    "skewness": round(float(series.skew()), 2),
                }
            )
        return stats

    def compute_rfm(
        self, df: pd.DataFrame, customer_col: str, date_col: str, amount_col: str
    ) -> pd.DataFrame:
        """Compute Recency, Frequency, Monetary scores per customer."""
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

    def compute_abc(self, df: pd.DataFrame, category_col: str, value_col: str) -> pd.DataFrame:
        """Perform ABC (Pareto) classification on categories."""
        summary = (
            df.groupby(category_col)[value_col]
            .agg(["sum", "count"])
            .sort_values("sum", ascending=False)
            .reset_index()
        )
        summary.columns = [category_col, "total_value", "transaction_count"]
        total = summary["total_value"].sum()
        summary["pct"] = summary["total_value"] / total
        summary["cum_pct"] = summary["pct"].cumsum()
        summary["abc_tier"] = summary["cum_pct"].apply(self._abc_label)
        return summary

    def detect_anomalies(self, df: pd.DataFrame, column: str) -> pd.DataFrame:
        """Flag outlier rows using IQR method."""
        series = df[column].dropna()
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        anomalies = df[(df[column] < lower) | (df[column] > upper)].copy()
        anomalies["anomaly_reason"] = anomalies[column].apply(
            lambda x: f"Below Q1-1.5*IQR ({lower:.2f})" if x < lower else f"Above Q3+1.5*IQR ({upper:.2f})"
        )
        return anomalies

    def to_json(self, data: Any) -> str:
        """Serialize data to JSON string for Dify agent input."""
        return json.dumps(data, ensure_ascii=False, default=str)

    @staticmethod
    def _classify_column(series: pd.Series) -> str:
        """Infer semantic type of a column."""
        dtype = series.dtype
        if pd.api.types.is_datetime64_any_dtype(dtype):
            return "datetime"
        if pd.api.types.is_numeric_dtype(dtype):
            unique_ratio = series.nunique() / len(series) if len(series) > 0 else 0
            if unique_ratio < 0.05 and series.nunique() < 20:
                return "categorical_numeric"
            return "numeric"
        if pd.api.types.is_string_dtype(dtype) or pd.api.types.is_object_dtype(dtype):
            unique_ratio = series.nunique() / len(series) if len(series) > 0 else 0
            if unique_ratio < 0.1:
                return "categorical"
            return "text"
        return "other"

    @staticmethod
    def _abc_label(cum_pct: float) -> str:
        if cum_pct <= 0.70:
            return "A"
        if cum_pct <= 0.95:
            return "B"
        return "C"
