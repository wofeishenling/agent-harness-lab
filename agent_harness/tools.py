"""Controlled 5-tool suite operating exclusively over Point-in-Time filtered data."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import timedelta
from typing import Any

from .guardrails import (
    ClosedSetCitationRegistry,
    ContractValidator,
    PITFilter,
    ToolCallGuard,
    parse_iso_utc,
)
from .types import Document


def _tokenize_mixed(text: str) -> set[str]:
    """Tokenize mixed English + Chinese text with unigrams/bigrams for clean stdlib search."""
    lowered = text.lower()
    words = set(re.findall(r"[a-z0-9_]{2,}", lowered))
    cjk_seqs = re.findall(r"[\u4e00-\u9fff]+", lowered)
    bigrams: set[str] = set()
    for seq in cjk_seqs:
        if len(seq) == 1:
            bigrams.add(seq)
        for i in range(len(seq) - 1):
            bigrams.add(seq[i : i + 2])
    return words | bigrams


class PITCorpusStore:
    """In-memory research corpus enforcing strict created_at <= cutoff boundaries."""

    def __init__(self, documents: list[Document]) -> None:
        self._documents = list(documents)

    def fingerprint(self) -> str:
        canonical = json.dumps(
            [
                {
                    "doc_id": d.doc_id,
                    "created_at": d.created_at,
                    "title": d.title,
                    "body_len": len(d.body),
                }
                for d in sorted(self._documents, key=lambda x: x.doc_id)
            ],
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    def _scoped(self, cutoff: str, enable_pit: bool) -> tuple[list[Document], int]:
        if not enable_pit:
            return list(self._documents), 0
        return PITFilter.filter_documents(self._documents, cutoff)

    def count_pit_blocked(self, cutoff: str) -> int:
        _, blocked = PITFilter.filter_documents(self._documents, cutoff)
        return blocked

    def get_preload_seed_and_filings(
        self, entity: str, cutoff: str, enable_pit: bool = True
    ) -> tuple[list[Document], int]:
        docs, blocked = self._scoped(cutoff, enable_pit)
        cutoff_dt = parse_iso_utc(cutoff)
        window_start = cutoff_dt - timedelta(days=30)
        selected: list[Document] = []
        for doc in docs:
            if doc.entity.lower() != entity.lower():
                continue
            doc_dt = parse_iso_utc(doc.created_at)
            if doc.doc_type in ("seed", "filing") and doc_dt >= window_start:
                selected.append(doc)
        selected.sort(
            key=lambda d: (
                0 if d.doc_type == "seed" else 1,
                -parse_iso_utc(d.created_at).timestamp()
                if d.doc_type == "filing"
                else parse_iso_utc(d.created_at).timestamp(),
            )
        )
        return selected, blocked

    def search(
        self,
        query: str,
        entity: str,
        cutoff: str,
        top_k: int = 5,
        enable_pit: bool = True,
    ) -> list[Document]:
        docs, _ = self._scoped(cutoff, enable_pit)
        q_tokens = _tokenize_mixed(query)
        scored: list[tuple[float, Document]] = []
        for doc in docs:
            if entity and doc.entity.lower() != entity.lower():
                continue
            d_tokens = _tokenize_mixed(f"{doc.title} {doc.body} {doc.source}")
            overlap = len(q_tokens & d_tokens)
            if overlap > 0 or doc.doc_type in ("flash", "report", "filing"):
                score = overlap + (0.25 if doc.doc_type == "report" else 0.0)
                scored.append((score, doc))
        scored.sort(key=lambda pair: (-pair[0], pair[1].created_at))
        return [d for _, d in scored[:top_k]]

    def get_filings(
        self,
        entity: str,
        cutoff: str,
        lookback_days: int = 30,
        enable_pit: bool = True,
    ) -> list[Document]:
        docs, _ = self._scoped(cutoff, enable_pit)
        cutoff_dt = parse_iso_utc(cutoff)
        start_dt = cutoff_dt - timedelta(days=lookback_days)
        res = [
            d
            for d in docs
            if d.entity.lower() == entity.lower()
            and d.doc_type == "filing"
            and parse_iso_utc(d.created_at) >= start_dt
        ]
        res.sort(key=lambda d: d.created_at)
        return res

    def get_calendar(
        self,
        entity: str,
        cutoff: str,
        window_days: int = 14,
        enable_pit: bool = True,
    ) -> list[Document]:
        docs, _ = self._scoped(cutoff, enable_pit)
        cutoff_dt = parse_iso_utc(cutoff)
        start_dt = cutoff_dt - timedelta(days=window_days)
        res = [
            d
            for d in docs
            if d.entity.lower() == entity.lower()
            and d.doc_type == "calendar"
            and parse_iso_utc(d.created_at) >= start_dt
        ]
        res.sort(key=lambda d: d.created_at)
        return res


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "search_materials",
        "description": "Search PIT-filtered news flashes and supply-chain notes. Returns closed-set Rxxxx labels and explicit already_full flags.",
        "parameters": {"query": "string", "top_k": "integer (default 5)"},
    },
    {
        "name": "read_documents",
        "description": "Batch read full bodies for Rxxxx refs where already_full is false. Do not call on refs marked already_full=true.",
        "parameters": {"ref_ids": "list[string]"},
    },
    {
        "name": "get_entity_filings",
        "description": "Fetch PIT-filtered official filings for entity within lookback_days.",
        "parameters": {"entity": "string", "lookback_days": "integer (default 30)"},
    },
    {
        "name": "get_event_calendar",
        "description": "Fetch PIT-filtered scheduled conferences, earnings dates, and catalyst events.",
        "parameters": {"entity": "string", "window_days": "integer (default 14)"},
    },
    {
        "name": "submit_report",
        "description": "Submit final structured event-propagation report strictly citing Rxxxx labels from tools.seen.",
        "parameters": {
            "status": "ok | no_signal | insufficient_data",
            "summary": "string",
            "earliest_source_ref": "string (Rxxxx)",
            "timeline": "list[{stage, ref_id, note, timestamp}]",
            "citations": "list[{ref_id, quote?, role?}]",
        },
    },
]


class ToolExecutor:
    """Executes the 5 controlled tools with guardrails and registry updates."""

    def __init__(
        self,
        store: PITCorpusStore,
        registry: ClosedSetCitationRegistry,
        guard: ToolCallGuard,
        entity: str,
        cutoff: str,
        enable_guardrails: bool = True,
        enable_pit_filter: bool = True,
    ) -> None:
        self.store = store
        self.registry = registry
        self.guard = guard
        self.entity = entity
        self.cutoff = cutoff
        self.enable_guardrails = enable_guardrails
        self.enable_pit_filter = enable_pit_filter

    def execute(
        self, call_id: str, name: str, arguments: dict[str, Any]
    ) -> dict[str, Any]:
        if self.enable_guardrails and name != "submit_report":
            dup_reason = self.guard.check_duplicate_call(name, arguments)
            if dup_reason:
                return {
                    "status": "blocked",
                    "intercept_reason": dup_reason,
                    "newly_exposed": 0,
                    "payload": {"error": dup_reason},
                    "full_text": f"[{name}] BLOCKED: {dup_reason}",
                    "folded_summary": f"- {name}: blocked duplicate call",
                }

        if name == "search_materials":
            return self._exec_search(arguments)
        if name == "read_documents":
            return self._exec_read(arguments)
        if name == "get_entity_filings":
            return self._exec_filings(arguments)
        if name == "get_event_calendar":
            return self._exec_calendar(arguments)
        if name == "submit_report":
            return self._exec_submit(arguments)

        err = f"UNKNOWN_TOOL: '{name}' is not in controlled toolset."
        return {
            "status": "error",
            "intercept_reason": err,
            "newly_exposed": 0,
            "payload": {"error": err},
            "full_text": err,
            "folded_summary": f"- {name}: unknown tool",
        }

    def _exec_search(self, arguments: dict[str, Any]) -> dict[str, Any]:
        query = str(arguments.get("query") or self.entity)
        top_k = int(arguments.get("top_k", 5))
        docs = self.store.search(
            query=query,
            entity=self.entity,
            cutoff=self.cutoff,
            top_k=top_k,
            enable_pit=self.enable_pit_filter,
        )
        seen_before = self.registry.seen_refs
        items: list[dict[str, Any]] = []
        newly_exposed = 0
        for doc in docs:
            entry = self.registry.register(doc)
            if entry.ref_id not in seen_before:
                newly_exposed += 1
            items.append(
                {
                    "ref_id": entry.ref_id,
                    "title": entry.title,
                    "source": entry.source,
                    "created_at": entry.created_at,
                    "char_len": entry.char_len,
                    "already_full": entry.already_full,
                    "content": entry.snippet,
                }
            )
        lines = [f"[search_materials q='{query}'] hits={len(items)}"]
        for it in items:
            tag = "已全" if it["already_full"] else f"摘要/共{it['char_len']}字,需read"
            lines.append(
                f"  - [{it['ref_id']}] ({tag}) {it['title']} [{it['source']} | {it['created_at']}]: {it['content']}"
            )
        refs_str = ", ".join(it["ref_id"] for it in items) or "none"
        return {
            "status": "ok",
            "intercept_reason": None,
            "newly_exposed": newly_exposed,
            "payload": {"query": query, "items": items},
            "full_text": "\n".join(lines),
            "folded_summary": f"- search_materials('{query}') -> {len(items)} hits [{refs_str}]",
        }

    def _exec_read(self, arguments: dict[str, Any]) -> dict[str, Any]:
        ref_ids = [str(r) for r in (arguments.get("ref_ids") or [])]
        blocked_items: list[dict[str, str]] = []
        if self.enable_guardrails:
            allowed_refs, blocked = self.guard.filter_read_refs(ref_ids, self.registry)
            for ref_id, code in blocked:
                blocked_items.append({"ref_id": ref_id, "reason": code})
        else:
            allowed_refs = [r for r in ref_ids if r in self.registry.seen_refs]
            for r in ref_ids:
                if r not in self.registry.seen_refs:
                    blocked_items.append({"ref_id": r, "reason": "UNKNOWN_REF"})

        loaded_docs: list[dict[str, Any]] = []
        for ref_id in allowed_refs:
            doc = self.registry.get_document(ref_id)
            if doc is not None:
                self.registry.mark_full(ref_id)
                loaded_docs.append(
                    {
                        "ref_id": ref_id,
                        "title": doc.title,
                        "source": doc.source,
                        "created_at": doc.created_at,
                        "body": doc.body,
                    }
                )

        lines = [
            f"[read_documents] loaded={len(loaded_docs)}, blocked={len(blocked_items)}"
        ]
        for b in blocked_items:
            lines.append(
                f"  ! BLOCKED {b['ref_id']}: {b['reason']} (body already in context)"
            )
        for d in loaded_docs:
            lines.append(
                f"  * [{d['ref_id']}] {d['title']} [{d['source']} | {d['created_at']}]:\n    {d['body']}"
            )

        intercept_reason = (
            "; ".join(f"{b['ref_id']}:{b['reason']}" for b in blocked_items)
            if blocked_items
            else None
        )
        status = "ok" if loaded_docs else "blocked"
        loaded_str = ", ".join(d["ref_id"] for d in loaded_docs) or "none"
        blocked_str = ", ".join(b["ref_id"] for b in blocked_items) or "none"
        return {
            "status": status,
            "intercept_reason": intercept_reason,
            "newly_exposed": 0,
            "payload": {"loaded": loaded_docs, "blocked": blocked_items},
            "full_text": "\n".join(lines),
            "folded_summary": f"- read_documents -> loaded [{loaded_str}], blocked [{blocked_str}]",
        }

    def _exec_filings(self, arguments: dict[str, Any]) -> dict[str, Any]:
        entity = str(arguments.get("entity") or self.entity)
        lookback_days = int(arguments.get("lookback_days", 30))
        docs = self.store.get_filings(
            entity=entity,
            cutoff=self.cutoff,
            lookback_days=lookback_days,
            enable_pit=self.enable_pit_filter,
        )
        seen_before = self.registry.seen_refs
        items = []
        newly_exposed = 0
        for doc in docs:
            entry = self.registry.register(doc)
            if entry.ref_id not in seen_before:
                newly_exposed += 1
            items.append(
                {
                    "ref_id": entry.ref_id,
                    "title": entry.title,
                    "source": entry.source,
                    "created_at": entry.created_at,
                    "already_full": entry.already_full,
                    "content": entry.snippet,
                }
            )
        refs_str = ", ".join(it["ref_id"] for it in items) or "none"
        lines = [f"[get_entity_filings {entity} {lookback_days}d] count={len(items)}"]
        for it in items:
            lines.append(
                f"  - [{it['ref_id']}] {it['title']} [{it['created_at']}]: {it['content']}"
            )
        return {
            "status": "ok",
            "intercept_reason": None,
            "newly_exposed": newly_exposed,
            "payload": {"items": items},
            "full_text": "\n".join(lines),
            "folded_summary": f"- get_entity_filings({entity}, {lookback_days}d) -> {len(items)} [{refs_str}]",
        }

    def _exec_calendar(self, arguments: dict[str, Any]) -> dict[str, Any]:
        entity = str(arguments.get("entity") or self.entity)
        window_days = int(arguments.get("window_days", 14))
        docs = self.store.get_calendar(
            entity=entity,
            cutoff=self.cutoff,
            window_days=window_days,
            enable_pit=self.enable_pit_filter,
        )
        seen_before = self.registry.seen_refs
        items = []
        newly_exposed = 0
        for doc in docs:
            entry = self.registry.register(doc, mark_full=True)
            if entry.ref_id not in seen_before:
                newly_exposed += 1
            items.append(
                {
                    "ref_id": entry.ref_id,
                    "title": entry.title,
                    "source": entry.source,
                    "created_at": entry.created_at,
                    "already_full": True,
                    "content": doc.body,
                }
            )
        refs_str = ", ".join(it["ref_id"] for it in items) or "none"
        lines = [f"[get_event_calendar {entity} {window_days}d] count={len(items)}"]
        for it in items:
            lines.append(
                f"  - [{it['ref_id']}] (已全) {it['title']} [{it['created_at']}]: {it['content']}"
            )
        return {
            "status": "ok",
            "intercept_reason": None,
            "newly_exposed": newly_exposed,
            "payload": {"items": items},
            "full_text": "\n".join(lines),
            "folded_summary": f"- get_event_calendar({entity}, {window_days}d) -> {len(items)} [{refs_str}]",
        }

    def _exec_submit(self, arguments: dict[str, Any]) -> dict[str, Any]:
        if not self.enable_guardrails:
            return {
                "status": "ok",
                "intercept_reason": None,
                "newly_exposed": 0,
                "payload": {
                    "hydrated": arguments,
                    "audit": {"guardrails_enabled": False},
                    "errors": [],
                },
                "full_text": "[submit_report] accepted (guardrails disabled)",
                "folded_summary": "- submit_report -> accepted (unverified)",
            }

        schema_ok, schema_errors = ContractValidator.validate(arguments)
        cite_ok, cite_errors, hydrated, audit = self.registry.verify_and_hydrate(
            arguments
        )
        all_errors = schema_errors + cite_errors
        if schema_ok and cite_ok:
            return {
                "status": "ok",
                "intercept_reason": None,
                "newly_exposed": 0,
                "payload": {"hydrated": hydrated, "audit": audit, "errors": []},
                "full_text": f"[submit_report] VERIFIED status={hydrated.get('status')} refs={audit['valid_refs_count']} overwrites={audit['hard_facts_overwritten']}",
                "folded_summary": f"- submit_report -> VERIFIED ({hydrated.get('status')})",
            }

        err_msg = "; ".join(all_errors)
        return {
            "status": "blocked",
            "intercept_reason": err_msg,
            "newly_exposed": 0,
            "payload": {"hydrated": hydrated, "audit": audit, "errors": all_errors},
            "full_text": f"[submit_report] REJECTED: {err_msg}",
            "folded_summary": f"- submit_report -> REJECTED ({len(all_errors)} errors)",
        }
