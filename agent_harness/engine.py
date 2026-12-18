"""Core ReAct Harness execution engine orchestrating context, guardrails, and replay."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from .budget import CalibratedTokenEstimator, FourLayerContextBuilder
from .guardrails import ClosedSetCitationRegistry, ToolCallGuard
from .llm import BaseLLMClient
from .replay import SQLiteTraceStore, compute_batch_hash
from .tools import TOOL_SCHEMAS, PITCorpusStore, ToolExecutor
from .types import (
    GuardrailEvent,
    HarnessOutcome,
    ToolCall,
    ToolResult,
    TraceRecord,
    TurnRecord,
)

SYSTEM_CONTRACT_V1 = """你是一个严格按历史时点（Point-in-Time）运行的事件复盘与证据溯源 Agent。
规则约束：
1. 只能使用工具返回的闭集引用标签（如 R0001），严禁外推或编造未见编号。
2. 严禁引用或推测 cutoff 截断时点之后的信息。
3. 检索结果已标记为「已全」的短文档，禁止再次调用 read_documents。
4. 最终必须调用 submit_report 提交结构化结论；若证据不足或无有效信号，必须诚实标注 insufficient_data 或 no_signal。"""


@dataclass(slots=True)
class HarnessConfig:
    max_turns: int = 8
    hot_token_budget: int = 1800
    total_token_budget: int = 6000
    keep_recent_full_turns: int = 2
    max_repair_retries: int = 1
    stagnation_threshold: int = 2
    full_inline_char_limit: int = 180
    enable_guardrails: bool = True
    enable_folding: bool = True
    enable_pit_filter: bool = True
    contract_version: str = "contract-v1.0"
    context_version: str = "ctx-4layer-v1.0"


class ReActHarnessEngine:
    """Orchestrates Turn-0 preload, controlled ReAct turns, single-retry repair, and SQLite caching."""

    def __init__(
        self,
        store: PITCorpusStore,
        llm: BaseLLMClient,
        trace_store: SQLiteTraceStore | None = None,
        config: HarnessConfig | None = None,
    ) -> None:
        self.store = store
        self.llm = llm
        self.trace_store = trace_store
        self.config = config or HarnessConfig()
        self.estimator = CalibratedTokenEstimator()

    def run(
        self,
        query: str,
        entity: str,
        cutoff: str,
        use_cache: bool = True,
    ) -> TraceRecord:
        batch_hash = compute_batch_hash(
            query=query,
            entity=entity,
            cutoff=cutoff,
            contract_version=self.config.contract_version,
            context_version=self.config.context_version,
            model_name=self.llm.model_name,
            corpus_fingerprint=self.store.fingerprint(),
        )
        if use_cache and self.trace_store is not None:
            cached = self.trace_store.get_by_batch_hash(batch_hash)
            if cached is not None:
                cached["replay_hit"] = True
                return self._hydrate_trace_from_dict(cached)

        registry = ClosedSetCitationRegistry(
            full_inline_char_limit=self.config.full_inline_char_limit
        )
        guard = ToolCallGuard(stagnation_threshold=self.config.stagnation_threshold)
        builder = FourLayerContextBuilder(
            estimator=self.estimator,
            hot_token_budget=self.config.hot_token_budget,
            total_token_budget=self.config.total_token_budget,
            keep_recent_full_turns=self.config.keep_recent_full_turns,
            enable_folding=self.config.enable_folding,
        )
        executor = ToolExecutor(
            store=self.store,
            registry=registry,
            guard=guard,
            entity=entity,
            cutoff=cutoff,
            enable_guardrails=self.config.enable_guardrails,
            enable_pit_filter=self.config.enable_pit_filter,
        )

        # Turn 0: Preload seed + 30d filings inside hot layer budget
        t0 = time.perf_counter()
        preload_docs, pit_blocked_count = self.store.get_preload_seed_and_filings(
            entity=entity, cutoff=cutoff, enable_pit=self.config.enable_pit_filter
        )
        hot_items: list[dict[str, Any]] = []
        preloaded_refs: list[str] = []
        for doc in preload_docs:
            entry = registry.register(doc, mark_full=True)
            preloaded_refs.append(entry.ref_id)
            hot_items.append(
                {
                    "ref_id": entry.ref_id,
                    "doc_id": doc.doc_id,
                    "title": doc.title,
                    "source": doc.source,
                    "created_at": doc.created_at,
                    "text": doc.body,
                }
            )

        scratchpad_tail = (
            f"目标实体：{entity} | 历史截断时点(cutoff)：{cutoff}\n"
            f"任务问题：{query}\n"
            f"当前可用闭集引用 tools.seen：{sorted(registry.seen_refs)}"
        )
        ctx0 = builder.build(SYSTEM_CONTRACT_V1, hot_items, [], scratchpad_tail)
        turn0_events: list[GuardrailEvent] = []
        if pit_blocked_count > 0:
            turn0_events.append(
                GuardrailEvent(
                    turn_index=0,
                    code="PIT_FILTER_ACTIVE",
                    severity="info",
                    detail=f"Blocked {pit_blocked_count} future doc(s) with created_at > {cutoff}.",
                )
            )
        for gap in ctx0.overflow_gaps:
            turn0_events.append(
                GuardrailEvent(
                    turn_index=0,
                    code="HOT_LAYER_OVERFLOW_GAP",
                    severity="warn",
                    detail=f"Deferred {gap.doc_id} (needs {gap.required_tokens}t, remaining {gap.remaining_tokens}t) without silent truncation.",
                )
            )

        preload_full = f"[Turn 0 Preload] loaded={len(preloaded_refs)} {preloaded_refs}, pit_blocked={pit_blocked_count}"
        preload_result = ToolResult(
            call_id="t0_preload",
            name="turn0_preload",
            status="ok",
            payload={"preloaded_refs": preloaded_refs, "pit_blocked": pit_blocked_count},
            full_text=preload_full,
            folded_summary=f"- Turn 0 preload -> {preloaded_refs} (pit_blocked={pit_blocked_count})",
            intercept_reason=None,
            tokens_full=self.estimator.estimate_text(preload_full),
            tokens_folded=self.estimator.estimate_text(
                f"- Turn 0 preload -> {preloaded_refs}"
            ),
        )
        turns: list[TurnRecord] = [
            TurnRecord(
                turn_index=0,
                context_tokens_before=ctx0.tokens_unfolded,
                context_tokens_after_folding=ctx0.tokens_folded,
                tokens_saved_folding=ctx0.tokens_saved_folding,
                layer_breakdown=ctx0.layer_breakdown,
                overflow_gaps=ctx0.overflow_gaps,
                assistant_thought="Turn 0 引擎自动预加载种子事件与近 30 天官方公告，并执行 PIT 时点截断与热点层预算检查。",
                tool_calls=[
                    ToolCall(
                        call_id="t0_preload",
                        name="turn0_preload",
                        arguments={"entity": entity, "cutoff": cutoff, "lookback_days": 30},
                    )
                ],
                tool_results=[preload_result],
                guardrail_events=turn0_events,
                latency_ms=round((time.perf_counter() - t0) * 1000, 2),
            )
        ]

        outcome: HarnessOutcome | None = None
        repair_attempts = 0
        repair_feedback = ""

        for turn_idx in range(1, self.config.max_turns + 1):
            t_start = time.perf_counter()
            tail = (
                f"目标实体：{entity} | 历史截断时点(cutoff)：{cutoff}\n"
                f"任务问题：{query}\n"
                f"当前可用闭集引用 tools.seen：{sorted(registry.seen_refs)}"
            )
            if repair_feedback:
                tail += f"\n[REPAIR_REQUIRED] 上轮提交未通过校验：{repair_feedback}"

            ctx = builder.build(SYSTEM_CONTRACT_V1, hot_items, turns, tail)

            try:
                llm_out = self.llm.next_action(
                    turn_index=turn_idx,
                    messages=ctx.messages,
                    tools_schema=TOOL_SCHEMAS,
                    context_meta={
                        "entity": entity,
                        "cutoff": cutoff,
                        "seen_refs": sorted(registry.seen_refs),
                        "already_full_refs": sorted(registry.already_full_refs),
                        "doc_to_ref": {
                            entry.doc_id: ref_id
                            for ref_id, entry in registry.export_map().items()
                        },
                        "repair_attempts": repair_attempts,
                    },
                )
            except Exception as exc:
                outcome = HarnessOutcome(
                    status="model_error",
                    final_payload={},
                    citation_audit={"all_citations_in_seen": False},
                    repair_attempts=repair_attempts,
                    error_detail=str(exc),
                )
                turns.append(
                    TurnRecord(
                        turn_index=turn_idx,
                        context_tokens_before=ctx.tokens_unfolded,
                        context_tokens_after_folding=ctx.tokens_folded,
                        tokens_saved_folding=ctx.tokens_saved_folding,
                        layer_breakdown=ctx.layer_breakdown,
                        overflow_gaps=ctx.overflow_gaps,
                        assistant_thought=f"上游模型调用异常: {exc}",
                        tool_calls=[],
                        tool_results=[],
                        guardrail_events=[
                            GuardrailEvent(
                                turn_index=turn_idx,
                                code="MODEL_ERROR",
                                severity="block",
                                detail=str(exc),
                            )
                        ],
                        latency_ms=round((time.perf_counter() - t_start) * 1000, 2),
                    )
                )
                break

            thought = str(llm_out.get("thought") or "")
            raw_calls = llm_out.get("tool_calls") or []
            turn_calls: list[ToolCall] = []
            turn_results: list[ToolResult] = []
            turn_events: list[GuardrailEvent] = []
            newly_exposed_total = 0
            had_submission = False

            for idx, rc in enumerate(raw_calls):
                call_id = f"t{turn_idx}_c{idx + 1}"
                name = str(rc.get("name") or "")
                args = dict(rc.get("arguments") or {})
                turn_calls.append(ToolCall(call_id=call_id, name=name, arguments=args))

                res_dict = executor.execute(call_id=call_id, name=name, arguments=args)
                newly_exposed_total += int(res_dict.get("newly_exposed", 0))

                full_t = self.estimator.estimate_text(res_dict["full_text"])
                fold_t = self.estimator.estimate_text(res_dict["folded_summary"])
                turn_results.append(
                    ToolResult(
                        call_id=call_id,
                        name=name,
                        status=res_dict["status"],
                        payload=res_dict["payload"],
                        full_text=res_dict["full_text"],
                        folded_summary=res_dict["folded_summary"],
                        intercept_reason=res_dict.get("intercept_reason"),
                        tokens_full=full_t,
                        tokens_folded=fold_t,
                    )
                )

                if res_dict.get("intercept_reason"):
                    code = (
                        "SUBMIT_VALIDATION_FAILED"
                        if name == "submit_report"
                        else "TOOL_GUARDRAIL_INTERCEPT"
                    )
                    turn_events.append(
                        GuardrailEvent(
                            turn_index=turn_idx,
                            code=code,
                            severity="block",
                            detail=str(res_dict["intercept_reason"]),
                        )
                    )

                if name == "submit_report":
                    had_submission = True
                    if res_dict["status"] == "ok":
                        hydrated = res_dict["payload"]["hydrated"]
                        audit = res_dict["payload"]["audit"]
                        if repair_attempts > 0:
                            turn_events.append(
                                GuardrailEvent(
                                    turn_index=turn_idx,
                                    code="SELF_REPAIRED_ON_RETRY",
                                    severity="info",
                                    detail="Submission passed schema and closed-set citation checks after single-retry repair.",
                                )
                            )
                        if audit.get("hard_facts_overwritten", 0) > 0:
                            turn_events.append(
                                GuardrailEvent(
                                    turn_index=turn_idx,
                                    code="HARD_FACT_OVERWRITTEN",
                                    severity="info",
                                    detail=f"Overwrote {audit['hard_facts_overwritten']} canonical timestamp/source field(s) from corpus canon.",
                                )
                            )
                        outcome = HarnessOutcome(
                            status=str(hydrated.get("status", "ok")),
                            final_payload=hydrated,
                            citation_audit=audit,
                            repair_attempts=repair_attempts,
                            error_detail=None,
                        )
                    else:
                        repair_feedback = str(res_dict.get("intercept_reason") or "Invalid submission")
                        if repair_attempts >= self.config.max_repair_retries:
                            outcome = HarnessOutcome(
                                status="model_error",
                                final_payload=res_dict["payload"].get("hydrated", {}),
                                citation_audit=res_dict["payload"].get("audit", {}),
                                repair_attempts=repair_attempts,
                                error_detail=f"Exceeded max_repair_retries ({self.config.max_repair_retries}): {repair_feedback}",
                            )
                        else:
                            repair_attempts += 1

            stagnated = guard.record_turn_progress(newly_exposed_total, had_submission)
            if stagnated and outcome is None:
                turn_events.append(
                    GuardrailEvent(
                        turn_index=turn_idx,
                        code="STAGNATION_WARNING",
                        severity="warn",
                        detail=f"No new materials exposed across {guard.consecutive_no_progress} consecutive turns.",
                    )
                )

            turns.append(
                TurnRecord(
                    turn_index=turn_idx,
                    context_tokens_before=ctx.tokens_unfolded,
                    context_tokens_after_folding=ctx.tokens_folded,
                    tokens_saved_folding=ctx.tokens_saved_folding,
                    layer_breakdown=ctx.layer_breakdown,
                    overflow_gaps=ctx.overflow_gaps,
                    assistant_thought=thought,
                    tool_calls=turn_calls,
                    tool_results=turn_results,
                    guardrail_events=turn_events,
                    latency_ms=round((time.perf_counter() - t_start) * 1000, 2),
                )
            )
            if outcome is not None:
                break

        if outcome is None:
            outcome = HarnessOutcome(
                status="insufficient_data",
                final_payload={
                    "status": "insufficient_data",
                    "summary": "达到最大 ReAct 轮次上限仍未能收敛有效结论。",
                    "citations": [],
                    "timeline": [],
                },
                citation_audit={"all_citations_in_seen": True, "valid_refs_count": 0},
                repair_attempts=repair_attempts,
                error_detail="max_turns_reached",
            )

        total_unfolded = sum(t.context_tokens_before for t in turns)
        total_folded = sum(t.context_tokens_after_folding for t in turns)
        total_saved = max(0, total_unfolded - total_folded)
        savings_pct = (
            round((total_saved / total_unfolded) * 100, 2) if total_unfolded > 0 else 0.0
        )
        intercept_count = sum(
            len([e for e in t.guardrail_events if e.severity == "block"]) for t in turns
        )

        trace = TraceRecord(
            trace_id=f"tr_{uuid.uuid4().hex[:10]}",
            batch_hash=batch_hash,
            cutoff=cutoff,
            query=query,
            entity=entity,
            contract_version=self.config.contract_version,
            context_version=self.config.context_version,
            model_name=self.llm.model_name,
            replay_hit=False,
            pit_blocked_count=pit_blocked_count,
            turns=turns,
            outcome=outcome,
            token_stats={
                "total_unfolded_tokens": total_unfolded,
                "total_folded_tokens": total_folded,
                "total_saved_tokens": total_saved,
                "folding_savings_pct": savings_pct,
                "total_turns": len(turns),
                "total_guardrail_intercepts": intercept_count,
            },
            citations_map=registry.export_map(),
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        if self.trace_store is not None:
            self.trace_store.save_trace(trace.to_dict())
        return trace

    @staticmethod
    def _hydrate_trace_from_dict(data: dict[str, Any]) -> TraceRecord:
        from .types import CitationEntry, OverflowGap

        turns: list[TurnRecord] = []
        for t in data["turns"]:
            turns.append(
                TurnRecord(
                    turn_index=t["turn_index"],
                    context_tokens_before=t["context_tokens_before"],
                    context_tokens_after_folding=t["context_tokens_after_folding"],
                    tokens_saved_folding=t["tokens_saved_folding"],
                    layer_breakdown=t["layer_breakdown"],
                    overflow_gaps=[OverflowGap(**g) for g in t["overflow_gaps"]],
                    assistant_thought=t["assistant_thought"],
                    tool_calls=[ToolCall(**c) for c in t["tool_calls"]],
                    tool_results=[ToolResult(**r) for r in t["tool_results"]],
                    guardrail_events=[GuardrailEvent(**e) for e in t["guardrail_events"]],
                    latency_ms=t["latency_ms"],
                )
            )
        citations_map = {
            k: CitationEntry(**v) for k, v in data["citations_map"].items()
        }
        return TraceRecord(
            trace_id=data["trace_id"],
            batch_hash=data["batch_hash"],
            cutoff=data["cutoff"],
            query=data["query"],
            entity=data["entity"],
            contract_version=data["contract_version"],
            context_version=data["context_version"],
            model_name=data["model_name"],
            replay_hit=bool(data.get("replay_hit", False)),
            pit_blocked_count=int(data["pit_blocked_count"]),
            turns=turns,
            outcome=HarnessOutcome(**data["outcome"]),
            token_stats=data["token_stats"],
            citations_map=citations_map,
            created_at=data["created_at"],
        )
