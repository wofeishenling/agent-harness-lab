"""Core data structures for traces, context budgets, citations, and guardrails."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class Document:
    """Single source record inside the Point-in-Time corpus."""

    doc_id: str
    title: str
    body: str
    source: str
    created_at: str
    entity: str
    doc_type: str = "news"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class CitationEntry:
    """Canonical record bound to a closed-set label such as R0001."""

    ref_id: str
    doc_id: str
    title: str
    created_at: str
    source: str
    already_full: bool
    char_len: int
    snippet: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ToolCall:
    """Structured tool invocation requested by the model."""

    call_id: str
    name: str
    arguments: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ToolResult:
    """Execution output for a tool call, carrying full and single-line folded forms."""

    call_id: str
    name: str
    status: str  # ok | blocked | error
    payload: dict[str, Any]
    full_text: str
    folded_summary: str
    intercept_reason: str | None = None
    tokens_full: int = 0
    tokens_folded: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class GuardrailEvent:
    """Audit event emitted whenever a guardrail blocks, warns, or repairs."""

    turn_index: int
    code: str
    severity: str  # info | warn | block
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class OverflowGap:
    """Explicit gap emitted when hot evidence exceeds layer token budget."""

    doc_id: str
    title: str
    required_tokens: int
    remaining_tokens: int
    reason: str = "hot_layer_budget_exceeded"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class TurnRecord:
    """Complete snapshot of a single ReAct turn for replay and offline diagnostics."""

    turn_index: int
    context_tokens_before: int
    context_tokens_after_folding: int
    tokens_saved_folding: int
    layer_breakdown: dict[str, int]
    overflow_gaps: list[OverflowGap]
    assistant_thought: str
    tool_calls: list[ToolCall]
    tool_results: list[ToolResult]
    guardrail_events: list[GuardrailEvent]
    latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_index": self.turn_index,
            "context_tokens_before": self.context_tokens_before,
            "context_tokens_after_folding": self.context_tokens_after_folding,
            "tokens_saved_folding": self.tokens_saved_folding,
            "layer_breakdown": dict(self.layer_breakdown),
            "overflow_gaps": [gap.to_dict() for gap in self.overflow_gaps],
            "assistant_thought": self.assistant_thought,
            "tool_calls": [call.to_dict() for call in self.tool_calls],
            "tool_results": [res.to_dict() for res in self.tool_results],
            "guardrail_events": [evt.to_dict() for evt in self.guardrail_events],
            "latency_ms": self.latency_ms,
        }


@dataclass(slots=True)
class HarnessOutcome:
    """Terminal result separating valid outputs, insufficient evidence, and errors."""

    status: str  # ok | no_signal | insufficient_data | model_error
    final_payload: dict[str, Any]
    citation_audit: dict[str, Any]
    repair_attempts: int = 0
    error_detail: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class TraceRecord:
    """Serializable full trajectory record persisted in SQLite and inspected in UI."""

    trace_id: str
    batch_hash: str
    cutoff: str
    query: str
    entity: str
    contract_version: str
    context_version: str
    model_name: str
    replay_hit: bool
    pit_blocked_count: int
    turns: list[TurnRecord]
    outcome: HarnessOutcome
    token_stats: dict[str, Any]
    citations_map: dict[str, CitationEntry]
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "batch_hash": self.batch_hash,
            "cutoff": self.cutoff,
            "query": self.query,
            "entity": self.entity,
            "contract_version": self.contract_version,
            "context_version": self.context_version,
            "model_name": self.model_name,
            "replay_hit": self.replay_hit,
            "pit_blocked_count": self.pit_blocked_count,
            "turns": [turn.to_dict() for turn in self.turns],
            "outcome": self.outcome.to_dict(),
            "token_stats": dict(self.token_stats),
            "citations_map": {k: v.to_dict() for k, v in self.citations_map.items()},
            "created_at": self.created_at,
        }
