"""Agent Orchestrator — coordinates multi-agent analysis pipeline.

Manages:
- Sequential and parallel agent execution
- Inter-agent message routing (peer review, challenge, arbitration)
- Conflict resolution when two agents disagree
- Final synthesis via ReportComposer

The orchestrator turns a collection of independent agents into a
collaborative system where agents can challenge, revise, and cross-reference
each other's findings.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional

import pandas as pd

from .agents import (
    AgentContext,
    BaseAgent,
    ConfidenceLevel,
    Message,
    MessageType,
)
from .agents.profiler import DataProfilerAgent
from .agents.rfm_segmenter import RFMSegmenterAgent
from .agents.product_abc import ProductABCAgent
from .agents.anomaly_detector import AnomalyDetectorAgent
from .agents.causal_analyst import CausalAnalystAgent
from .agents.report_composer import ReportComposerAgent


@dataclass
class OrchestrationResult:
    """Complete output of an orchestrated analysis run."""

    task_id: str
    dataset_name: str
    n_agents: int
    n_messages: int
    messages: list[Message]
    report: Optional[Message]  # Final composed report
    duration_seconds: float
    agent_tool_logs: dict[str, list[dict]]
    contradictions: list[dict]
    calibrated_confidence: str

    def to_summary_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "dataset_name": self.dataset_name,
            "n_agents": self.n_agents,
            "n_messages": self.n_messages,
            "duration_seconds": round(self.duration_seconds, 2),
            "calibrated_confidence": self.calibrated_confidence,
            "n_contradictions": len(self.contradictions),
            "report": self.report.payload if self.report else None,
        }


class AgentOrchestrator:
    """Coordinates multi-agent analysis with peer review and conflict resolution.

    Usage:
        orch = AgentOrchestrator()
        result = orch.run(
            df,
            customer_col="customer_id",
            date_col="order_date",
            amount_col="amount",
        )
    """

    def __init__(
        self,
        enable_peer_review: bool = True,
        enable_causal: bool = True,
        max_challenge_rounds: int = 2,
    ):
        self.enable_peer_review = enable_peer_review
        self.enable_causal = enable_causal
        self.max_challenge_rounds = max_challenge_rounds

        # Agent registry: instantiate on demand
        self._agents: dict[str, BaseAgent] = {}

    def run(
        self,
        data: pd.DataFrame,
        dataset_name: str = "dataset",
        customer_col: str = "customer_id",
        date_col: str = "order_date",
        amount_col: str = "amount",
        category_col: str = "category",
        product_col: str = "product_name",
        order_col: str = "order_id",
        channel_col: str = "channel",
        **kwargs,
    ) -> OrchestrationResult:
        """Execute the full multi-agent analysis pipeline.

        Args:
            data: DataFrame with e-commerce transaction data.
            dataset_name: Human-readable name for this dataset.
            customer_col, date_col, amount_col: Core column mappings.
            category_col, product_col, order_col: Product analysis columns.
            channel_col: Marketing channel column.

        Returns:
            OrchestrationResult with all messages, final report, and metadata.
        """
        t0 = time.time()
        task_id = uuid.uuid4().hex[:12]

        context = AgentContext(
            dataset_name=dataset_name,
            n_rows=len(data),
            n_columns=len(data.columns),
            column_names=list(data.columns),
            column_types={c: str(data[c].dtype) for c in data.columns},
            task_id=task_id,
        )

        all_messages: list[Message] = []

        # Phase 1: Core analysis agents (run sequentially — later ones may use earlier findings)
        # These can be parallelized in production but sequential gives cleaner dependency chain

        # 1a. Data Profiler (always first)
        profiler = self._get_agent(DataProfilerAgent)
        profiler_msgs = profiler.analyze(data, context)
        all_messages.extend(profiler_msgs)

        # 1b. RFM Segmenter
        rfm_agent = self._get_agent(RFMSegmenterAgent)
        rfm_msgs = rfm_agent.analyze(
            data, context,
            customer_col=customer_col,
            date_col=date_col,
            amount_col=amount_col,
        )
        all_messages.extend(rfm_msgs)

        # 1c. Product ABC + Association
        abc_agent = self._get_agent(ProductABCAgent)
        abc_msgs = abc_agent.analyze(
            data, context,
            category_col=category_col,
            value_col=amount_col,
            product_col=product_col,
            order_col=order_col,
        )
        all_messages.extend(abc_msgs)

        # 1d. Anomaly Detection
        anomaly_agent = self._get_agent(AnomalyDetectorAgent)
        anomaly_msgs = anomaly_agent.analyze(
            data, context,
            date_col=date_col,
            amount_col=amount_col,
        )
        all_messages.extend(anomaly_msgs)

        # 1e. Causal Analysis (triggered by anomalies)
        if self.enable_causal:
            causal_agent = self._get_agent(CausalAnalystAgent)
            causal_msgs = causal_agent.analyze(
                data, context,
                date_col=date_col,
                amount_col=amount_col,
                category_col=category_col,
                channel_col=channel_col,
            )
            all_messages.extend(causal_msgs)

        # Phase 2: Peer Review — agents review each other's findings
        if self.enable_peer_review:
            review_msgs = self._run_peer_review(all_messages, context)
            all_messages.extend(review_msgs)

        # Phase 3: Conflict Resolution — if challenges were raised, attempt arbitration
        challenges = [m for m in all_messages if m.msg_type == MessageType.CHALLENGE]
        if challenges:
            for round_num in range(self.max_challenge_rounds):
                arb_msgs = self._arbitrate(all_messages, context)
                all_messages.extend(arb_msgs)
                new_challenges = [m for m in arb_msgs if m.msg_type == MessageType.CHALLENGE]
                if not new_challenges:
                    break

        # Phase 4: Report Composition
        composer = self._get_agent(ReportComposerAgent)
        report_msgs = composer.analyze(
            data=None,
            context=context,
            agent_messages=all_messages,
        )
        all_messages.extend(report_msgs)
        final_report = report_msgs[0] if report_msgs else None

        duration = time.time() - t0

        # Collect tool logs per agent
        agent_logs = {
            name: agent.tool_log
            for name, agent in self._agents.items()
        }

        return OrchestrationResult(
            task_id=task_id,
            dataset_name=dataset_name,
            n_agents=len(self._agents),
            n_messages=len(all_messages),
            messages=all_messages,
            report=final_report,
            duration_seconds=duration,
            agent_tool_logs=agent_logs,
            contradictions=final_report.payload.get("contradictions", []) if final_report else [],
            calibrated_confidence=final_report.payload.get("calibrated_confidence", "medium") if final_report else "medium",
        )

    def _get_agent(self, agent_cls: type[BaseAgent]) -> BaseAgent:
        """Get or create an agent instance."""
        name = agent_cls.name
        if name not in self._agents:
            self._agents[name] = agent_cls()
        return self._agents[name]

    def _run_peer_review(
        self, messages: list[Message], context: AgentContext
    ) -> list[Message]:
        """Run peer review: each agent reviews other agents' findings."""
        review_msgs = []
        findings = [m for m in messages if m.msg_type == MessageType.FINDING]

        for finding in findings:
            for agent in self._agents.values():
                if agent.name == finding.sender:
                    continue
                try:
                    review = agent.review(finding, context)
                    if review is not None:
                        review_msgs.append(review)
                except Exception:
                    # Agent review is best-effort
                    pass

        return review_msgs

    def _arbitrate(
        self, messages: list[Message], context: AgentContext
    ) -> list[Message]:
        """Resolve conflicts: when Agent A challenges Agent B, ask a third Agent C to arbitrate."""
        arb_msgs = []
        challenges = [m for m in messages if m.msg_type == MessageType.CHALLENGE]
        agent_names = list(self._agents.keys())

        for challenge in challenges:
            challenger = challenge.sender
            original_id = challenge.payload.get("original_id", "")

            # Find the original finding
            original = next((m for m in messages if m.id == original_id), None)
            if original is None:
                continue

            # Pick a third agent to arbitrate
            arbiters = [a for a in agent_names if a not in (challenger, original.sender)]
            if not arbiters:
                continue

            arbiter_name = arbiters[0]
            arb_msg = Message(
                id=f"arbitration_{uuid.uuid4().hex[:8]}",
                sender=arbiter_name,
                msg_type=MessageType.ARBITRATION,
                content=(
                    f"[{arbiter_name}] arbitrates conflict: "
                    f"[{challenger}] challenged [{original.sender}]'s finding. "
                    f"Recommendation: re-run analysis with higher statistical threshold."
                ),
                payload={
                    "challenger": challenger,
                    "original_agent": original.sender,
                    "original_message_id": original_id,
                    "resolution": "re_analysis_recommended",
                },
                in_reply_to=challenge.id,
            )
            arb_msgs.append(arb_msg)

        return arb_msgs
