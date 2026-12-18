"""Process-verified SFT trajectory exporter & DPO preference pair miner."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .engine import SYSTEM_CONTRACT_V1
from .types import TraceRecord


class ProcessVerifiedExporter:
    """Exports clean multi-turn Tool-Calling SFT data and self-repair DPO pairs."""

    @staticmethod
    def _trace_dict(trace: TraceRecord | dict[str, Any]) -> dict[str, Any]:
        return trace.to_dict() if isinstance(trace, TraceRecord) else trace

    @classmethod
    def is_sft_clean(cls, trace: TraceRecord | dict[str, Any]) -> bool:
        t = cls._trace_dict(trace)
        outcome = t.get("outcome") or {}
        if outcome.get("status") != "ok":
            return False
        audit = outcome.get("citation_audit") or {}
        if not audit.get("all_citations_in_seen", False):
            return False
        return True

    @classmethod
    def export_sft(
        cls, traces: list[TraceRecord | dict[str, Any]], include_repaired: bool = True
    ) -> list[dict[str, Any]]:
        """Convert verified ReAct runs into OpenAI multi-turn tool-calling SFT records."""
        records: list[dict[str, Any]] = []
        for raw in traces:
            t = cls._trace_dict(raw)
            if not cls.is_sft_clean(t):
                continue

            messages: list[dict[str, Any]] = [
                {"role": "system", "content": SYSTEM_CONTRACT_V1},
                {
                    "role": "user",
                    "content": f"Entity: {t['entity']} | Cutoff: {t['cutoff']}\nQuery: {t['query']}",
                },
            ]
            for turn in t["turns"]:
                if turn["turn_index"] == 0:
                    continue
                # Skip failed submission turns when distilling clean trajectories
                has_submit_error = any(
                    r["name"] == "submit_report" and r["status"] != "ok"
                    for r in turn["tool_results"]
                )
                if has_submit_error:
                    if not include_repaired:
                        continue
                    continue

                tool_calls_fmt = [
                    {
                        "id": tc["call_id"],
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": json.dumps(tc["arguments"], ensure_ascii=False),
                        },
                    }
                    for tc in turn["tool_calls"]
                ]
                messages.append(
                    {
                        "role": "assistant",
                        "content": turn["assistant_thought"],
                        "tool_calls": tool_calls_fmt,
                    }
                )
                for tr in turn["tool_results"]:
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tr["call_id"],
                            "name": tr["name"],
                            "content": tr["full_text"],
                        }
                    )

            final_payload = (t.get("outcome") or {}).get("final_payload") or {}
            messages.append(
                {
                    "role": "assistant",
                    "content": json.dumps(final_payload, ensure_ascii=False),
                }
            )
            records.append(
                {
                    "trace_id": t["trace_id"],
                    "batch_hash": t["batch_hash"],
                    "entity": t["entity"],
                    "cutoff": t["cutoff"],
                    "messages": messages,
                    "meta": {
                        "repair_attempts": t["outcome"].get("repair_attempts", 0),
                        "valid_refs": t["outcome"]
                        .get("citation_audit", {})
                        .get("valid_refs_count", 0),
                    },
                }
            )
        return records

    @classmethod
    def export_dpo(
        cls, traces: list[TraceRecord | dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Mine (prompt, chosen, rejected) DPO pairs from self-repair & read-dedup events."""
        pairs: list[dict[str, Any]] = []
        for raw in traces:
            t = cls._trace_dict(raw)
            turns = t.get("turns") or []
            for idx in range(len(turns) - 1):
                cur = turns[idx]
                nxt = turns[idx + 1]
                rejected_submit = next(
                    (
                        tc
                        for tc, tr in zip(cur["tool_calls"], cur["tool_results"])
                        if tc["name"] == "submit_report" and tr["status"] != "ok"
                    ),
                    None,
                )
                chosen_submit = next(
                    (
                        tc
                        for tc, tr in zip(nxt["tool_calls"], nxt["tool_results"])
                        if tc["name"] == "submit_report" and tr["status"] == "ok"
                    ),
                    None,
                )
                if rejected_submit and chosen_submit:
                    pairs.append(
                        {
                            "pair_type": "citation_self_repair",
                            "trace_id": t["trace_id"],
                            "prompt": f"Entity: {t['entity']} | Cutoff: {t['cutoff']}\nQuery: {t['query']}\nTask: Submit structured report strictly citing tools.seen.",
                            "chosen": json.dumps(
                                chosen_submit["arguments"], ensure_ascii=False
                            ),
                            "rejected": json.dumps(
                                rejected_submit["arguments"], ensure_ascii=False
                            ),
                            "violation_reason": cur["tool_results"][-1].get(
                                "intercept_reason"
                            ),
                        }
                    )

            # Also mine redundant already_full read avoidance preference pairs
            for turn in turns:
                for tr in turn["tool_results"]:
                    if tr["name"] == "read_documents" and (
                        tr.get("payload", {}).get("blocked")
                    ):
                        blocked = tr["payload"]["blocked"]
                        loaded = tr["payload"].get("loaded") or []
                        allowed_ids = [d["ref_id"] for d in loaded]
                        requested_ids = allowed_ids + [b["ref_id"] for b in blocked]
                        pairs.append(
                            {
                                "pair_type": "efficiency_read_dedup",
                                "trace_id": t["trace_id"],
                                "prompt": f"Choose non-redundant document refs to read for {t['entity']} (skip items marked already_full=true).",
                                "chosen": json.dumps(
                                    {"name": "read_documents", "arguments": {"ref_ids": allowed_ids}},
                                    ensure_ascii=False,
                                ),
                                "rejected": json.dumps(
                                    {"name": "read_documents", "arguments": {"ref_ids": requested_ids}},
                                    ensure_ascii=False,
                                ),
                                "violation_reason": tr.get("intercept_reason"),
                            }
                        )
        return pairs

    @staticmethod
    def write_jsonl(rows: list[dict[str, Any]], path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps(row, ensure_ascii=False) for row in rows]
        out.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        return out
