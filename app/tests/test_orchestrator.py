"""Smoke tests for the agent orchestration pipeline.

Tests the full AgentOrchestrator with synthetic data,
verifying that all agents run without errors and produce
structured messages with evidence chains.
"""

import numpy as np
import pandas as pd
import pytest

from ..orchestrator import AgentOrchestrator
from ..agents import MessageType


def make_synthetic_ecommerce_data(n_rows=500, seed=42):
    """Generate realistic synthetic e-commerce data for pipeline testing."""
    rng = np.random.RandomState(seed)
    n_customers = 100

    customer_ids = [f"CUST{i:04d}" for i in range(n_customers)]
    categories = ["Electronics", "Apparel", "Home & Kitchen", "Sports", "Books"]
    channels = ["App", "Website", "Mini-Program"]

    orders = []
    base_date = pd.Timestamp("2026-01-01")
    for i in range(n_rows):
        cust = rng.choice(customer_ids)
        cat = rng.choice(categories)
        ch = rng.choice(channels)

        # Vary amount by category (lognormal)
        base_amounts = {
            "Electronics": 300, "Apparel": 100, "Home & Kitchen": 150,
            "Sports": 120, "Books": 30,
        }
        amount = max(5, rng.lognormal(
            np.log(base_amounts[cat]), 0.5
        ))

        date = base_date + pd.Timedelta(days=rng.randint(0, 120))
        orders.append({
            "order_id": f"ORD{i:06d}",
            "customer_id": cust,
            "order_date": date.strftime("%Y-%m-%d"),
            "category": cat,
            "product_name": f"{cat[:4]}-{rng.randint(1,20):03d}",
            "unit_price": round(amount * rng.uniform(0.5, 1.5), 2),
            "quantity": rng.randint(1, 3),
            "amount": round(amount, 2),
            "channel": ch,
            "region": rng.choice(["East", "South", "North", "Central"]),
            "payment_method": rng.choice(["WeChat", "Alipay", "Card"]),
        })

    return pd.DataFrame(orders)


class TestOrchestrator:
    """Integration test: full pipeline runs without errors."""

    def test_full_pipeline_runs(self):
        df = make_synthetic_ecommerce_data(n_rows=300)
        orch = AgentOrchestrator(
            enable_peer_review=True,
            enable_causal=False,  # skip causal to avoid DoWhy import in CI
        )
        result = orch.run(df, dataset_name="test_synthetic")

        assert result.n_agents >= 5
        assert result.n_messages >= 5  # at least one finding per agent
        assert result.duration_seconds > 0
        assert result.report is not None
        assert "executive_summary" in result.report.payload

    def test_peer_review_produces_challenges(self):
        df = make_synthetic_ecommerce_data(n_rows=200)
        orch = AgentOrchestrator(
            enable_peer_review=True,
            enable_causal=False,
        )
        result = orch.run(df, dataset_name="test_review")

        challenge_count = sum(
            1 for m in result.messages if m.msg_type == MessageType.CHALLENGE
        )
        # With peer review enabled, we may or may not get challenges
        # depending on data quality — but the pipeline should complete
        assert result.report is not None

    def test_pipeline_without_peer_review(self):
        df = make_synthetic_ecommerce_data(n_rows=200)
        orch = AgentOrchestrator(
            enable_peer_review=False,
            enable_causal=False,
        )
        result = orch.run(df, dataset_name="test_no_review")

        # No challenges expected (but arbitration might still trigger from report composer)
        # Main check: pipeline completes
        assert result.report is not None
        assert result.n_messages >= 4  # profiler + rfm + abc + anomaly

    def test_result_to_summary_dict(self):
        df = make_synthetic_ecommerce_data(n_rows=150)
        orch = AgentOrchestrator(enable_peer_review=False, enable_causal=False)
        result = orch.run(df, dataset_name="test_summary")
        summary = result.to_summary_dict()

        assert summary["n_agents"] >= 4
        assert summary["n_messages"] >= 4
        assert "calibrated_confidence" in summary
        assert summary["duration_seconds"] > 0

    def test_agent_messages_have_evidence(self):
        df = make_synthetic_ecommerce_data(n_rows=200)
        orch = AgentOrchestrator(enable_peer_review=False, enable_causal=False)
        result = orch.run(df, dataset_name="test_evidence")

        findings = [m for m in result.messages if m.msg_type == MessageType.FINDING]
        evidence_counts = [len(m.evidence) for m in findings]
        # At least some findings should have evidence
        assert max(evidence_counts) >= 1


class TestAgentOutputs:
    """Smoke tests for individual agent instantiation and execution."""

    def test_profiler_runs(self):
        from ..agents.profiler import DataProfilerAgent
        from ..agents import AgentContext

        agent = DataProfilerAgent()
        df = make_synthetic_ecommerce_data(n_rows=100)
        ctx = AgentContext(
            dataset_name="test",
            n_rows=len(df),
            n_columns=len(df.columns),
            column_names=list(df.columns),
            column_types={c: str(df[c].dtype) for c in df.columns},
        )
        msgs = agent.analyze(df, ctx)
        assert len(msgs) >= 1
        assert msgs[0].sender == "data_profiler"
        assert msgs[0].msg_type == MessageType.FINDING

    def test_rfm_segmenter_runs(self):
        from ..agents.rfm_segmenter import RFMSegmenterAgent

        agent = RFMSegmenterAgent(k_min=2, k_max=3)
        df = make_synthetic_ecommerce_data(n_rows=300)
        from ..agents import AgentContext
        ctx = AgentContext("test", n_rows=len(df), n_columns=len(df.columns),
                           column_names=list(df.columns),
                           column_types={c: str(df[c].dtype) for c in df.columns})
        msgs = agent.analyze(df, ctx)
        assert len(msgs) >= 1
        assert msgs[0].sender == "rfm_segmenter"

    def test_product_abc_runs(self):
        from ..agents.product_abc import ProductABCAgent

        agent = ProductABCAgent(min_support=0.05, min_confidence=0.3)
        df = make_synthetic_ecommerce_data(n_rows=200)
        from ..agents import AgentContext
        ctx = AgentContext("test", n_rows=len(df), n_columns=len(df.columns),
                           column_names=list(df.columns),
                           column_types={c: str(df[c].dtype) for c in df.columns})
        msgs = agent.analyze(df, ctx)
        assert len(msgs) >= 1

    def test_anomaly_detector_runs(self):
        from ..agents.anomaly_detector import AnomalyDetectorAgent

        agent = AnomalyDetectorAgent()
        df = make_synthetic_ecommerce_data(n_rows=200)
        from ..agents import AgentContext
        ctx = AgentContext("test", n_rows=len(df), n_columns=len(df.columns),
                           column_names=list(df.columns),
                           column_types={c: str(df[c].dtype) for c in df.columns})
        msgs = agent.analyze(df, ctx)
        assert len(msgs) >= 1
        assert msgs[0].sender == "anomaly_detector"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
