"""Report Composer Agent — cross-agent synthesis with consistency checking.

Collects findings from all agents, checks for contradictions, assigns
confidence-weighted summary, and produces a structured report payload
ready for LLM narrative generation (via Dify).
"""

from typing import Any

import numpy as np

from . import (
    BaseAgent,
    AgentContext,
    ConfidenceLevel,
    Evidence,
    Message,
    MessageType,
)


class ReportComposerAgent(BaseAgent):
    name = "report_composer"
    description = "Cross-agent synthesis: consistency checking, confidence calibration, structured report assembly"

    def analyze(
        self, data: Any, context: AgentContext, **kwargs
    ) -> list[Message]:
        """Synthesize all agent findings into a structured report summary."""
        all_messages: list[Message] = kwargs.get("agent_messages", [])

        if not all_messages:
            return [self._make_message(
                MessageType.FINDING,
                "No agent findings to compose — pipeline may have failed upstream.",
                {"error": "no_messages"},
                confidence=ConfidenceLevel.HIGH,
            )]

        # Group messages by agent
        by_agent: dict[str, list[Message]] = {}
        for msg in all_messages:
            by_agent.setdefault(msg.sender, []).append(msg)

        # 1. Count and categorize
        n_findings = sum(1 for m in all_messages if m.msg_type == MessageType.FINDING)
        n_challenges = sum(1 for m in all_messages if m.msg_type == MessageType.CHALLENGE)

        # 2. Confidence distribution
        conf_counts = {level: 0 for level in ConfidenceLevel}
        for msg in all_messages:
            conf_counts[msg.confidence] += 1

        # 3. Cross-agent consistency check
        contradictions = self._detect_contradictions(all_messages)

        # 4. Key findings summary
        high_conf = [m for m in all_messages if m.confidence == ConfidenceLevel.HIGH]
        key_findings = [
            {"agent": m.sender, "finding": m.content[:200], "confidence": m.confidence.value}
            for m in high_conf[:8]
        ]

        # 5. Overall confidence calibration
        avg_evidence_count = np.mean([len(m.evidence) for m in all_messages if m.evidence])
        calibrated_confidence = self._calibrate_confidence(
            conf_counts, n_challenges, contradictions, avg_evidence_count
        )

        # 6. Executive summary
        summary = self._build_summary(
            by_agent, conf_counts, contradictions, calibrated_confidence
        )

        report_payload = {
            "dataset": context.dataset_name,
            "task_id": context.task_id,
            "agents_engaged": list(by_agent.keys()),
            "n_findings": n_findings,
            "n_challenges": n_challenges,
            "n_contradictions": len(contradictions),
            "confidence_distribution": {k.value: v for k, v in conf_counts.items()},
            "calibrated_confidence": calibrated_confidence,
            "key_findings": key_findings,
            "contradictions": contradictions,
            "executive_summary": summary,
            "all_messages": [m.to_dict() for m in all_messages],
        }

        return [self._make_message(
            MessageType.FINDING,
            summary,
            report_payload,
            confidence=ConfidenceLevel(calibrated_confidence),
            evidence=[
                Evidence(
                    method="cross_agent_synthesis",
                    statistic=n_findings,
                    n_samples=len(all_messages),
                )
            ],
        )]

    def _detect_contradictions(self, messages: list[Message]) -> list[dict]:
        """Naive contradiction detection: check for semantically opposite claims.

        Uses keyword-based heuristics as a lightweight first pass.
        Full NLP contradiction detection would use NLI models.
        """
        contradictions = []
        findings = [m for m in messages if m.msg_type == MessageType.FINDING]
        challs = {m.in_reply_to: m for m in messages if m.msg_type == MessageType.CHALLENGE}

        for m in challs.values():
            contradictions.append({
                "challenged_by": m.sender,
                "original_agent": m.payload.get("original_id", "unknown"),
                "reason": m.content[:200],
            })

        # Surface-level semantic opposites
        positive_words = {"increase", "growth", "improvement", "high", "strong", "significant"}
        negative_words = {"decrease", "decline", "drop", "low", "weak", "not significant"}

        for i, m1 in enumerate(findings):
            for m2 in findings[i + 1:]:
                if m1.sender == m2.sender:
                    continue
                words1 = set(m1.content.lower().split())
                words2 = set(m2.content.lower().split())

                has_pos = bool(words1 & positive_words) and bool(words2 & negative_words)
                has_neg = bool(words1 & negative_words) and bool(words2 & positive_words)

                if has_pos or has_neg:
                    contradictions.append({
                        "challenged_by": f"{m2.sender} (auto-detected)",
                        "original_agent": m1.sender,
                        "reason": f"Potential semantic contradiction between [{m1.sender}] and [{m2.sender}]",
                    })

        return contradictions[:5]

    def _calibrate_confidence(
        self,
        conf_counts: dict[ConfidenceLevel, int],
        n_challenges: int,
        contradictions: list,
        avg_evidence: float,
    ) -> str:
        """Heuristic confidence calibration based on challenge rate and evidence strength."""
        total = sum(conf_counts.values()) or 1
        high_pct = conf_counts[ConfidenceLevel.HIGH] / total
        challenge_rate = n_challenges / max(total, 1)

        if len(contradictions) > 0 or challenge_rate > 0.3:
            return "low"
        if high_pct > 0.5 and avg_evidence >= 2 and challenge_rate < 0.1:
            return "high"
        return "medium"

    def _build_summary(
        self,
        by_agent: dict[str, list],
        conf_counts: dict[ConfidenceLevel, int],
        contradictions: list,
        calibrated: str,
    ) -> str:
        parts = [
            f"Analysis complete: {len(by_agent)} agents generated "
            f"{conf_counts[ConfidenceLevel.HIGH]} high-confidence, "
            f"{conf_counts[ConfidenceLevel.MEDIUM]} medium, "
            f"{conf_counts[ConfidenceLevel.LOW]} low, and "
            f"{conf_counts[ConfidenceLevel.SPECULATIVE]} speculative findings.",
        ]
        if contradictions:
            parts.append(
                f"{len(contradictions)} potential contradictions detected — "
                f"manual review recommended."
            )
        else:
            parts.append("No contradictions detected across agents.")
        parts.append(f"Overall report confidence: {calibrated}.")
        return " ".join(parts)
