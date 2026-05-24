"""Base agent framework with structured communication protocol.

Defines the abstract BaseAgent class that all analytical agents inherit from,
a Message protocol for inter-agent communication, and enums for message types
and confidence levels.
"""

from __future__ import annotations

import json
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


class ConfidenceLevel(str, Enum):
    """Evidence-grounded confidence in a finding."""

    HIGH = "high"  # Backed by statistical test with p < 0.01
    MEDIUM = "medium"  # Statistical test significant at p < 0.05
    LOW = "low"  # Indicative but not statistically validated
    SPECULATIVE = "speculative"  # Pattern observation, no formal test


class MessageType(str, Enum):
    """Types of inter-agent messages."""

    FINDING = "finding"  # An agent's analytical conclusion
    CHALLENGE = "challenge"  # Disagreement with another agent's finding
    REQUEST = "request"  # Request data/analysis from another agent
    RESPONSE = "response"  # Response to a request
    REVISION = "revision"  # Revised finding after challenge
    ARBITRATION = "arbitration"  # Third-agent arbitration result


@dataclass
class Evidence:
    """Evidence chain backing a finding."""

    method: str  # e.g. "gmm_clustering", "isolation_forest", "chi_square_test"
    statistic: Optional[float] = None  # e.g. BIC value, F-statistic
    p_value: Optional[float] = None
    effect_size: Optional[float] = None
    n_samples: Optional[int] = None
    raw_output: Optional[dict] = None


@dataclass
class Message:
    """Structured inter-agent message."""

    id: str
    sender: str
    msg_type: MessageType
    content: str  # Human-readable summary
    payload: dict  # Structured data (JSON-serializable)
    confidence: ConfidenceLevel = ConfidenceLevel.MEDIUM
    evidence: list[Evidence] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)
    in_reply_to: Optional[str] = None  # ID of message being replied to

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "sender": self.sender,
            "type": self.msg_type.value,
            "content": self.content,
            "payload": self.payload,
            "confidence": self.confidence.value,
            "evidence": [
                {
                    "method": e.method,
                    "statistic": e.statistic,
                    "p_value": e.p_value,
                    "effect_size": e.effect_size,
                    "n_samples": e.n_samples,
                }
                for e in self.evidence
            ],
            "timestamp": self.timestamp,
            "in_reply_to": self.in_reply_to,
        }


@dataclass
class AgentContext:
    """Shared context available to all agents during an analysis run."""

    dataset_name: str
    n_rows: int
    n_columns: int
    column_names: list[str]
    column_types: dict[str, str]
    task_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    metadata: dict = field(default_factory=dict)


class BaseAgent(ABC):
    """Abstract base for all analytical agents.

    Each agent:
    - Has a unique name and description
    - Accepts data + context, produces a list of Messages
    - Can review another agent's findings (peer review)
    - Tracks its own tool invocations for auditability
    """

    name: str
    description: str

    def __init__(self):
        self._messages: list[Message] = []
        self._tool_log: list[dict] = []

    @abstractmethod
    def analyze(
        self, data: Any, context: AgentContext, **kwargs
    ) -> list[Message]:
        """Run this agent's primary analysis. Must be implemented by subclasses."""
        ...

    def review(self, finding: Message, context: AgentContext) -> Optional[Message]:
        """Peer-review another agent's finding. Override for custom review logic.

        Default: accept with no challenge if confidence >= MEDIUM.
        """
        if finding.confidence in (ConfidenceLevel.LOW, ConfidenceLevel.SPECULATIVE):
            return Message(
                id=uuid.uuid4().hex[:12],
                sender=self.name,
                msg_type=MessageType.CHALLENGE,
                content=f"[{self.name}] flags low-confidence finding from [{finding.sender}]: "
                        f"confidence={finding.confidence.value}, consider strengthening evidence.",
                payload={"original_id": finding.id, "concern": "low_confidence"},
                confidence=ConfidenceLevel.MEDIUM,
            )
        return None

    def _make_message(
        self,
        msg_type: MessageType,
        content: str,
        payload: dict,
        confidence: ConfidenceLevel = ConfidenceLevel.MEDIUM,
        evidence: Optional[list[Evidence]] = None,
        in_reply_to: Optional[str] = None,
    ) -> Message:
        msg = Message(
            id=uuid.uuid4().hex[:12],
            sender=self.name,
            msg_type=msg_type,
            content=content,
            payload=payload,
            confidence=confidence,
            evidence=evidence or [],
            in_reply_to=in_reply_to,
        )
        self._messages.append(msg)
        return msg

    def _log_tool(self, tool_name: str, inputs: dict, outputs: dict):
        self._tool_log.append(
            {
                "tool": tool_name,
                "inputs": inputs,
                "outputs": {k: str(v)[:200] for k, v in outputs.items()},
                "timestamp": time.time(),
            }
        )

    @property
    def messages(self) -> list[Message]:
        return self._messages

    @property
    def tool_log(self) -> list[dict]:
        return self._tool_log
