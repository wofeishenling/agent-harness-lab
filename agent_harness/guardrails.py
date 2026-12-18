"""Production guardrails: Point-in-Time cutoff, closed-set citations, dedup, and schema checks."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any

from .types import CitationEntry, Document

_REF_PATTERN = re.compile(r"^R\d{4}$")


def parse_iso_utc(ts: str) -> datetime:
    """Parse an ISO-8601 timestamp into timezone-aware UTC datetime."""
    cleaned = ts.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


class PITFilter:
    """Strictly filters corpus rows so created_at > cutoff data never enters prompts or tools."""

    @staticmethod
    def filter_documents(docs: list[Document], cutoff: str) -> tuple[list[Document], int]:
        cutoff_dt = parse_iso_utc(cutoff)
        allowed: list[Document] = []
        blocked = 0
        for doc in docs:
            if parse_iso_utc(doc.created_at) <= cutoff_dt:
                allowed.append(doc)
            else:
                blocked += 1
        return allowed, blocked


class ClosedSetCitationRegistry:
    """Maps internal document IDs to closed-set per-run labels (R0001..R00NN).

    Why: Exposing raw auto-increment database IDs lets models extrapolate non-existent
    IDs inside sparse gaps. Closed-set labels bind every exposed document to an explicit
    tools.seen whitelist and allow deterministic hard-fact overwrite on submission.
    """

    def __init__(self, full_inline_char_limit: int = 180) -> None:
        self.full_inline_char_limit = full_inline_char_limit
        self._doc_to_ref: dict[str, str] = {}
        self._ref_to_entry: dict[str, CitationEntry] = {}
        self._ref_to_doc: dict[str, Document] = {}
        self._counter = 0

    @property
    def seen_refs(self) -> set[str]:
        return set(self._ref_to_entry.keys())

    @property
    def already_full_refs(self) -> set[str]:
        return {
            ref_id
            for ref_id, entry in self._ref_to_entry.items()
            if entry.already_full
        }

    def export_map(self) -> dict[str, CitationEntry]:
        return dict(self._ref_to_entry)

    def register(self, doc: Document, mark_full: bool | None = None) -> CitationEntry:
        if doc.doc_id in self._doc_to_ref:
            ref_id = self._doc_to_ref[doc.doc_id]
            entry = self._ref_to_entry[ref_id]
            if mark_full:
                entry.already_full = True
            return entry

        self._counter += 1
        ref_id = f"R{self._counter:04d}"
        is_short = len(doc.body) <= self.full_inline_char_limit
        already_full = bool(mark_full) if mark_full is not None else is_short
        snippet = (
            doc.body
            if already_full
            else doc.body[: self.full_inline_char_limit].rstrip() + "..."
        )
        entry = CitationEntry(
            ref_id=ref_id,
            doc_id=doc.doc_id,
            title=doc.title,
            created_at=doc.created_at,
            source=doc.source,
            already_full=already_full,
            char_len=len(doc.body),
            snippet=snippet,
        )
        self._doc_to_ref[doc.doc_id] = ref_id
        self._ref_to_entry[ref_id] = entry
        self._ref_to_doc[ref_id] = doc
        return entry

    def mark_full(self, ref_id: str) -> None:
        if ref_id in self._ref_to_entry:
            self._ref_to_entry[ref_id].already_full = True

    def get_document(self, ref_id: str) -> Document | None:
        return self._ref_to_doc.get(ref_id)

    def verify_and_hydrate(
        self, payload: dict[str, Any]
    ) -> tuple[bool, list[str], dict[str, Any], dict[str, Any]]:
        """Validate all citations against tools.seen and overwrite hard facts from canon."""
        errors: list[str] = []
        hydrated = json.loads(json.dumps(payload, ensure_ascii=False))
        seen = self.seen_refs
        raw_citations = hydrated.get("citations") or []
        timeline = hydrated.get("timeline") or []
        earliest_ref = hydrated.get("earliest_source_ref")

        checked_refs: list[str] = []
        invalid_refs: list[str] = []
        hard_facts_overwritten = 0
        quote_mismatches: list[str] = []

        def _validate_ref(ref_val: Any, context_name: str) -> Document | None:
            if not isinstance(ref_val, str) or not _REF_PATTERN.match(ref_val):
                errors.append(
                    f"{context_name} has invalid closed-set label '{ref_val}' (expected R0001 style)."
                )
                invalid_refs.append(str(ref_val))
                return None
            if ref_val not in seen:
                errors.append(
                    f"Citation '{ref_val}' in {context_name} is not in tools.seen ({sorted(seen)})."
                )
                invalid_refs.append(ref_val)
                return None
            checked_refs.append(ref_val)
            return self._ref_to_doc[ref_val]

        if earliest_ref is not None:
            doc = _validate_ref(earliest_ref, "earliest_source_ref")
            if doc is not None:
                hydrated["earliest_confirmed_at"] = doc.created_at
                hydrated["earliest_source"] = doc.source

        new_citations: list[dict[str, Any]] = []
        for idx, item in enumerate(raw_citations):
            if isinstance(item, str):
                ref_id = item
                item_obj: dict[str, Any] = {"ref_id": ref_id}
            elif isinstance(item, dict):
                ref_id = item.get("ref_id")
                item_obj = dict(item)
            else:
                errors.append(f"citations[{idx}] must be string or object.")
                continue

            doc = _validate_ref(ref_id, f"citations[{idx}]")
            if doc is not None:
                if (
                    item_obj.get("created_at") not in (None, doc.created_at)
                    or item_obj.get("source") not in (None, doc.source)
                    or item_obj.get("title") not in (None, doc.title)
                ):
                    hard_facts_overwritten += 1
                item_obj["doc_id"] = doc.doc_id
                item_obj["title"] = doc.title
                item_obj["created_at"] = doc.created_at
                item_obj["source"] = doc.source

                quote = item_obj.get("quote")
                if quote:
                    norm_quote = _normalize_ws(str(quote))
                    norm_doc = _normalize_ws(f"{doc.title} {doc.body}")
                    if norm_quote and norm_quote not in norm_doc:
                        quote_mismatches.append(f"{ref_id}: quote not verbatim in doc")
                        errors.append(
                            f"Verbatim quote check failed for {ref_id}: '{quote[:40]}...'"
                        )
            new_citations.append(item_obj)
        hydrated["citations"] = new_citations

        new_timeline: list[dict[str, Any]] = []
        for idx, step in enumerate(timeline):
            if not isinstance(step, dict):
                errors.append(f"timeline[{idx}] must be an object.")
                continue
            step_obj = dict(step)
            doc = _validate_ref(step_obj.get("ref_id"), f"timeline[{idx}]")
            if doc is not None:
                if step_obj.get("timestamp") not in (None, doc.created_at):
                    hard_facts_overwritten += 1
                step_obj["timestamp"] = doc.created_at
                step_obj["source"] = doc.source
                step_obj["doc_id"] = doc.doc_id
            new_timeline.append(step_obj)
        hydrated["timeline"] = new_timeline

        audit = {
            "total_refs_checked": len(checked_refs) + len(invalid_refs),
            "valid_refs_count": len(checked_refs),
            "invalid_refs": invalid_refs,
            "hard_facts_overwritten": hard_facts_overwritten,
            "quote_mismatches": quote_mismatches,
            "all_citations_in_seen": len(invalid_refs) == 0 and len(errors) == 0,
        }
        return len(errors) == 0, errors, hydrated, audit


class ContractValidator:
    """Validates final submit_report JSON schema and separates status semantics."""

    ALLOWED_STATUSES = {"ok", "no_signal", "insufficient_data"}

    @classmethod
    def validate(cls, payload: dict[str, Any]) -> tuple[bool, list[str]]:
        errors: list[str] = []
        if not isinstance(payload, dict):
            return False, ["submit_report payload must be a JSON object."]

        status = payload.get("status")
        if status not in cls.ALLOWED_STATUSES:
            errors.append(
                f"status must be one of {sorted(cls.ALLOWED_STATUSES)}, got '{status}'."
            )

        summary = payload.get("summary")
        if not isinstance(summary, str) or len(summary.strip()) < 10:
            errors.append("summary must be a non-empty string (>= 10 chars).")

        citations = payload.get("citations")
        if not isinstance(citations, list):
            errors.append("citations must be a list.")
        elif status == "ok" and len(citations) == 0:
            errors.append("status='ok' requires at least 1 grounded citation.")

        timeline = payload.get("timeline")
        if not isinstance(timeline, list):
            errors.append("timeline must be a list.")
        elif status == "ok" and len(timeline) == 0:
            errors.append("status='ok' requires at least 1 timeline step.")

        if status == "ok" and not payload.get("earliest_source_ref"):
            errors.append("status='ok' requires earliest_source_ref.")

        return len(errors) == 0, errors


class ToolCallGuard:
    """Blocks redundant reads, duplicate tool calls, and detects multi-turn stagnation."""

    def __init__(self, stagnation_threshold: int = 2) -> None:
        self.stagnation_threshold = stagnation_threshold
        self._seen_signatures: set[str] = set()
        self.consecutive_no_progress = 0

    @staticmethod
    def _canonical_signature(name: str, arguments: dict[str, Any]) -> str:
        return f"{name}:{json.dumps(arguments, sort_keys=True, ensure_ascii=False)}"

    def check_duplicate_call(self, name: str, arguments: dict[str, Any]) -> str | None:
        sig = self._canonical_signature(name, arguments)
        if sig in self._seen_signatures:
            return f"DUPLICATE_TOOL_CALL: '{name}' with identical args already ran."
        self._seen_signatures.add(sig)
        return None

    def filter_read_refs(
        self, ref_ids: list[str], registry: ClosedSetCitationRegistry
    ) -> tuple[list[str], list[tuple[str, str]]]:
        """Return (allowed_refs, [(blocked_ref, reason_code), ...])."""
        allowed: list[str] = []
        blocked: list[tuple[str, str]] = []
        seen = registry.seen_refs
        full_refs = registry.already_full_refs

        for ref_id in ref_ids:
            if ref_id not in seen:
                blocked.append((ref_id, "UNKNOWN_REF_READ_BLOCKED"))
            elif ref_id in full_refs:
                blocked.append((ref_id, "ALREADY_FULL_READ_BLOCKED"))
            else:
                allowed.append(ref_id)
        return allowed, blocked

    def record_turn_progress(self, newly_exposed_count: int, had_submission: bool) -> bool:
        """Return True if consecutive fruitless turns reached stagnation_threshold."""
        if newly_exposed_count > 0 or had_submission:
            self.consecutive_no_progress = 0
            return False
        self.consecutive_no_progress += 1
        return self.consecutive_no_progress >= self.stagnation_threshold
