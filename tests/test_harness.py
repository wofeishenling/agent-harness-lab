"""Comprehensive stdlib unittest suite for agent-harness-lab guardrails and replay."""

from __future__ import annotations

import unittest

from agent_harness.budget import CalibratedTokenEstimator, FourLayerContextBuilder
from agent_harness.engine import HarnessConfig, ReActHarnessEngine
from agent_harness.exporter import ProcessVerifiedExporter
from agent_harness.fixtures import build_synthetic_corpus
from agent_harness.guardrails import (
    ClosedSetCitationRegistry,
    PITFilter,
    ToolCallGuard,
)
from agent_harness.llm import BaseLLMClient, ScriptedDemoLLM
from agent_harness.replay import SQLiteTraceStore
from agent_harness.tools import PITCorpusStore
from agent_harness.types import Document


class _DoubleFailSubmitLLM(BaseLLMClient):
    model_name = "test/double-fail"

    def next_action(self, turn_index, messages, tools_schema, context_meta):
        return {
            "thought": f"Attempt {turn_index} submitting unknown citation R0099.",
            "tool_calls": [
                {
                    "name": "submit_report",
                    "arguments": {
                        "status": "ok",
                        "summary": "Repeatedly invalid submission for retry cap test.",
                        "earliest_source_ref": "R0099",
                        "timeline": [{"stage": "bad", "ref_id": "R0099", "note": "invalid"}],
                        "citations": [{"ref_id": "R0099"}],
                    },
                }
            ],
        }


class _DuplicateCallLLM(BaseLLMClient):
    model_name = "test/dup-call"

    def next_action(self, turn_index, messages, tools_schema, context_meta):
        if turn_index in (1, 2):
            return {
                "thought": "Search materials",
                "tool_calls": [
                    {
                        "name": "search_materials",
                        "arguments": {"query": "芯脉光电 800G", "top_k": 5},
                    }
                ],
            }
        return {
            "thought": "Stop after duplicate guard",
            "tool_calls": [
                {
                    "name": "submit_report",
                    "arguments": {
                        "status": "ok",
                        "summary": "Duplicate search was intercepted cleanly before submission.",
                        "earliest_source_ref": "R0001",
                        "timeline": [{"stage": "seed", "ref_id": "R0001", "note": "seed"}],
                        "citations": [{"ref_id": "R0001"}],
                    },
                }
            ],
        }


class AgentHarnessTestSuite(unittest.TestCase):
    def setUp(self) -> None:
        self.cutoff = "2026-06-10T12:00:00Z"
        self.corpus = build_synthetic_corpus()
        self.store = PITCorpusStore(self.corpus)

    def test_calibrated_token_estimator_body_vs_heading(self) -> None:
        est = CalibratedTokenEstimator()
        text = "芯脉光电硅光引擎良率突破"  # 12 CJK chars
        body_tokens = est.estimate_text(text, is_heading=False)
        heading_tokens = est.estimate_text(text, is_heading=True)
        # 12 / 1.45 = 8.27 -> 9; 12 / 1.25 = 9.6 -> 10
        self.assertEqual(body_tokens, 9)
        self.assertEqual(heading_tokens, 10)
        self.assertGreaterEqual(heading_tokens, body_tokens)

    def test_four_layer_context_explicit_overflow_gap_never_silently_truncates(self) -> None:
        oversized_store = PITCorpusStore(
            build_synthetic_corpus(include_oversized_hot_doc=True)
        )
        engine = ReActHarnessEngine(
            store=oversized_store,
            llm=ScriptedDemoLLM("clean_fast_path"),
            config=HarnessConfig(hot_token_budget=400),
        )
        trace = engine.run(
            query="验证超大热层文档缺口上报告警",
            entity="SynSemi",
            cutoff=self.cutoff,
            use_cache=False,
        )
        turn0 = trace.turns[0]
        self.assertGreaterEqual(len(turn0.overflow_gaps), 1)
        self.assertIn(
            "HOT_LAYER_OVERFLOW_GAP",
            [ev.code for ev in turn0.guardrail_events],
        )

    def test_pit_filter_blocks_future_documents_across_all_tools(self) -> None:
        allowed, blocked = PITFilter.filter_documents(self.corpus, self.cutoff)
        self.assertEqual(blocked, 3)  # DOC_SYN_FUTURE_901, 902, DOC_HEL_FUTURE_901
        self.assertTrue(all(d.created_at <= self.cutoff for d in allowed))

        search_hits = self.store.search(
            query="业绩预告 165%", entity="SynSemi", cutoff=self.cutoff, enable_pit=True
        )
        self.assertFalse(any("FUTURE" in d.doc_id for d in search_hits))

    def test_closed_set_citation_whitelist_rejects_hallucinated_ref(self) -> None:
        reg = ClosedSetCitationRegistry()
        doc = Document(
            doc_id="D1",
            title="Test",
            body="Sample body content",
            source="OfficialFiling",
            created_at="2026-06-10T10:00:00Z",
            entity="SynSemi",
        )
        entry = reg.register(doc)
        self.assertEqual(entry.ref_id, "R0001")

        ok, errors, _, audit = reg.verify_and_hydrate(
            {
                "status": "ok",
                "summary": "Testing invalid citation detection.",
                "earliest_source_ref": "R0001",
                "timeline": [{"stage": "x", "ref_id": "R0001"}],
                "citations": [{"ref_id": "R0001"}, {"ref_id": "R0099"}],
            }
        )
        self.assertFalse(ok)
        self.assertFalse(audit["all_citations_in_seen"])
        self.assertTrue(any("R0099" in e for e in errors))

    def test_hard_fact_overwrite_restores_canonical_timestamp_and_source(self) -> None:
        reg = ClosedSetCitationRegistry()
        doc = Document(
            doc_id="D1",
            title="Canonical Title",
            body="800G optical engine certified.",
            source="OfficialFiling",
            created_at="2026-06-10T11:30:00Z",
            entity="SynSemi",
        )
        reg.register(doc)
        ok, _, hydrated, audit = reg.verify_and_hydrate(
            {
                "status": "ok",
                "summary": "Testing hard-fact overwrite.",
                "earliest_source_ref": "R0001",
                "timeline": [
                    {"stage": "s", "ref_id": "R0001", "timestamp": "1999-01-01T00:00:00Z"}
                ],
                "citations": [
                    {
                        "ref_id": "R0001",
                        "source": "FakeBlog",
                        "created_at": "1999-01-01T00:00:00Z",
                        "quote": "800G optical engine certified.",
                    }
                ],
            }
        )
        self.assertTrue(ok)
        self.assertGreaterEqual(audit["hard_facts_overwritten"], 2)
        self.assertEqual(hydrated["citations"][0]["source"], "OfficialFiling")
        self.assertEqual(hydrated["citations"][0]["created_at"], "2026-06-10T11:30:00Z")
        self.assertEqual(hydrated["timeline"][0]["timestamp"], "2026-06-10T11:30:00Z")

    def test_already_full_read_blocked_by_guardrail(self) -> None:
        engine = ReActHarnessEngine(
            store=self.store,
            llm=ScriptedDemoLLM("demo_full_guardrails"),
            config=HarnessConfig(),
        )
        trace = engine.run("测试已全防重读", "SynSemi", self.cutoff, use_cache=False)
        turn2 = trace.turns[2]
        read_res = turn2.tool_results[0]
        self.assertIn("ALREADY_FULL_READ_BLOCKED", read_res.intercept_reason or "")
        blocked_refs = [b["ref_id"] for b in read_res.payload["blocked"]]
        flash_ref = next(
            ref for ref, entry in trace.citations_map.items() if entry.doc_id == "DOC_SYN_004"
        )
        self.assertIn(flash_ref, blocked_refs)

    def test_duplicate_tool_call_interception(self) -> None:
        engine = ReActHarnessEngine(
            store=self.store,
            llm=_DuplicateCallLLM(),
            config=HarnessConfig(),
        )
        trace = engine.run("测试重复工具拦截", "SynSemi", self.cutoff, use_cache=False)
        turn2 = trace.turns[2]
        self.assertEqual(turn2.tool_results[0].status, "blocked")
        self.assertIn("DUPLICATE_TOOL_CALL", turn2.tool_results[0].intercept_reason or "")

    def test_rolling_two_turn_folding_reduces_prompt_tokens(self) -> None:
        engine = ReActHarnessEngine(
            store=self.store,
            llm=ScriptedDemoLLM("demo_full_guardrails"),
            config=HarnessConfig(keep_recent_full_turns=2, enable_folding=True),
        )
        trace = engine.run("测试滚动两轮折叠", "SynSemi", self.cutoff, use_cache=False)
        self.assertGreater(trace.token_stats["total_saved_tokens"], 50)
        self.assertGreater(trace.token_stats["folding_savings_pct"], 3.0)
        self.assertLess(
            trace.turns[-1].context_tokens_after_folding,
            trace.turns[-1].context_tokens_before,
        )

    def test_single_retry_self_repair_succeeds_and_caps_at_one_retry(self) -> None:
        # Case A: 1 retry succeeds
        engine_ok = ReActHarnessEngine(
            store=self.store,
            llm=ScriptedDemoLLM("demo_full_guardrails"),
            config=HarnessConfig(max_repair_retries=1),
        )
        trace_ok = engine_ok.run("自修复成功", "SynSemi", self.cutoff, use_cache=False)
        self.assertEqual(trace_ok.outcome.status, "ok")
        self.assertEqual(trace_ok.outcome.repair_attempts, 1)

        # Case B: failing twice stops at model_error instead of looping endlessly
        engine_fail = ReActHarnessEngine(
            store=self.store,
            llm=_DoubleFailSubmitLLM(),
            config=HarnessConfig(max_repair_retries=1),
        )
        trace_fail = engine_fail.run("二次失败上限", "SynSemi", self.cutoff, use_cache=False)
        self.assertEqual(trace_fail.outcome.status, "model_error")
        self.assertEqual(trace_fail.outcome.repair_attempts, 1)
        self.assertEqual(len(trace_fail.turns), 3)  # Turn 0 + Turn 1 + Turn 2 (capped)

    def test_failure_taxonomy_separates_insufficient_data_from_model_error(self) -> None:
        eng_insuff = ReActHarnessEngine(
            store=self.store,
            llm=ScriptedDemoLLM("stagnation_no_signal"),
            config=HarnessConfig(),
        )
        tr_insuff = eng_insuff.run(
            "赫利俄斯传闻核查", "HeliosRobotics", self.cutoff, use_cache=False
        )
        self.assertEqual(tr_insuff.outcome.status, "insufficient_data")

        eng_err = ReActHarnessEngine(
            store=self.store,
            llm=ScriptedDemoLLM("model_error_sim"),
            config=HarnessConfig(),
        )
        tr_err = eng_err.run("模型异常分类", "SynSemi", self.cutoff, use_cache=False)
        self.assertEqual(tr_err.outcome.status, "model_error")
        self.assertIn("429", tr_err.outcome.error_detail or "")

    def test_sqlite_batch_hash_deterministic_replay_hit(self) -> None:
        db = SQLiteTraceStore(":memory:")
        engine = ReActHarnessEngine(
            store=self.store,
            llm=ScriptedDemoLLM("clean_fast_path"),
            trace_store=db,
            config=HarnessConfig(),
        )
        tr1 = engine.run("确定性重放测试", "SynSemi", self.cutoff, use_cache=True)
        tr2 = engine.run("确定性重放测试", "SynSemi", self.cutoff, use_cache=True)
        db.close()

        self.assertFalse(tr1.replay_hit)
        self.assertTrue(tr2.replay_hit)
        self.assertEqual(tr1.batch_hash, tr2.batch_hash)
        self.assertEqual(tr1.trace_id, tr2.trace_id)

    def test_process_verified_sft_and_dpo_exporter(self) -> None:
        eng_ok = ReActHarnessEngine(
            store=self.store, llm=ScriptedDemoLLM("demo_full_guardrails")
        )
        eng_insuff = ReActHarnessEngine(
            store=self.store, llm=ScriptedDemoLLM("stagnation_no_signal")
        )
        tr_ok = eng_ok.run("SFT/DPO 导出", "SynSemi", self.cutoff, use_cache=False)
        tr_insuff = eng_insuff.run(
            "不足样本过滤", "HeliosRobotics", self.cutoff, use_cache=False
        )

        sft_rows = ProcessVerifiedExporter.export_sft([tr_ok, tr_insuff])
        dpo_rows = ProcessVerifiedExporter.export_dpo([tr_ok, tr_insuff])

        self.assertEqual(len(sft_rows), 1)
        self.assertEqual(sft_rows[0]["trace_id"], tr_ok.trace_id)
        pair_types = {row["pair_type"] for row in dpo_rows}
        self.assertIn("citation_self_repair", pair_types)
        self.assertIn("efficiency_read_dedup", pair_types)


if __name__ == "__main__":
    unittest.main()
