"""LLM adapters: zero-key deterministic ScriptedDemoLLM + stdlib OpenAICompatibleClient."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from typing import Any


class BaseLLMClient(ABC):
    """Unified interface for scripted mock models and OpenAI-compatible endpoints."""

    model_name: str = "base-llm"

    @abstractmethod
    def next_action(
        self,
        turn_index: int,
        messages: list[dict[str, str]],
        tools_schema: list[dict[str, Any]],
        context_meta: dict[str, Any],
    ) -> dict[str, Any]:
        """Return {'thought': str, 'tool_calls': [{'name': str, 'arguments': dict}]}."""


class ScriptedDemoLLM(BaseLLMClient):
    """Deterministic scripted LLM simulating real ReAct failure & recovery behaviors."""

    def __init__(self, scenario: str = "demo_full_guardrails") -> None:
        self.scenario = scenario
        self.model_name = f"scripted/{scenario}"

    def next_action(
        self,
        turn_index: int,
        messages: list[dict[str, str]],
        tools_schema: list[dict[str, Any]],
        context_meta: dict[str, Any],
    ) -> dict[str, Any]:
        if self.scenario == "demo_full_guardrails":
            return self._demo_full_guardrails(turn_index, context_meta)
        if self.scenario == "unprotected_hallucination_baseline":
            return self._unprotected_baseline(turn_index, context_meta)
        if self.scenario == "stagnation_no_signal":
            return self._stagnation_no_signal(turn_index, context_meta)
        if self.scenario == "clean_fast_path":
            return self._clean_fast_path(turn_index, context_meta)
        if self.scenario == "model_error_sim":
            raise RuntimeError("Simulated upstream LLM HTTP 429 rate-limit")
        return self._clean_fast_path(turn_index, context_meta)

    def _demo_full_guardrails(
        self, turn_index: int, context_meta: dict[str, Any]
    ) -> dict[str, Any]:
        seen = context_meta.get("seen_refs", [])
        doc_to_ref = context_meta.get("doc_to_ref") or {}
        r_seed = doc_to_ref.get("DOC_SYN_001", "R0001")
        r_filing = doc_to_ref.get("DOC_SYN_002", "R0002")
        r_flash = doc_to_ref.get("DOC_SYN_004", "R0004")
        r_note = doc_to_ref.get("DOC_SYN_005", "R0005")
        r_cal = doc_to_ref.get("DOC_SYN_006", "R0006")
        if turn_index == 1:
            return {
                "thought": "已预加载种子与近30天公告，先检索供应链传播材料并拉取近期事件日历，确认最早信源路径。",
                "tool_calls": [
                    {
                        "name": "search_materials",
                        "arguments": {"query": "芯脉光电 800G 光引擎 量产 良率", "top_k": 5},
                    },
                    {
                        "name": "get_event_calendar",
                        "arguments": {"entity": context_meta["entity"], "window_days": 14},
                    },
                ],
            }
        if turn_index == 2:
            # Deliberately request short flash (already_full=True) AND deep note (already_full=False)
            # so the guardrail demonstrates intercepting redundant reads while allowing real reads.
            read_targets = [r for r in (r_flash, r_note) if r in seen] or seen[-2:]
            return {
                "thought": "补充读取深层纪要正文（同时尝试读取短快讯以演示冗余拦截护栏）。",
                "tool_calls": [
                    {
                        "name": "read_documents",
                        "arguments": {"ref_ids": read_targets},
                    }
                ],
            }
        if turn_index == 3:
            # Deliberately emit a hallucinated R0099 label AND an inaccurate timestamp on filing
            # to demonstrate closed-set whitelist enforcement + single-retry self-repair.
            return {
                "thought": "尝试直接提交复盘报告（此轮故意包含未见标签 R0099 与日期偏差以触发契约修复）。",
                "tool_calls": [
                    {
                        "name": "submit_report",
                        "arguments": {
                            "status": "ok",
                            "summary": "芯脉光电 800G 硅光引擎行情由早期供应链传闻起步，随后短快讯跟进并在官方扩产公告落地时确认。",
                            "earliest_source_ref": r_seed,
                            "timeline": [
                                {"stage": "传闻扩散", "ref_id": r_seed, "note": "渠道首次提及送样进展", "timestamp": "2026-06-08T09:10:00Z"},
                                {"stage": "官方确认", "ref_id": r_filing, "note": "公告披露产线验证结果", "timestamp": "2026-06-15T00:00:00Z"},
                            ],
                            "citations": [
                                {"ref_id": r_seed, "role": "seed_rumor"},
                                {"ref_id": r_filing, "role": "official_filing"},
                                {"ref_id": "R0099", "role": "hallucinated_ref"},
                            ],
                        },
                    }
                ],
            }
        # Turn 4 (single-retry self-repair): replace R0099 with verified seen refs
        return {
            "thought": f"收到闭集引用拦截反馈，移除不在 tools.seen 中的 R0099，仅引用已验证正文 {r_seed}/{r_filing}/{r_note}/{r_cal} 完成自修复提交。",
            "tool_calls": [
                {
                    "name": "submit_report",
                    "arguments": {
                        "status": "ok",
                        "summary": f"芯脉光电（SynSemi）800G 硅光引擎催化链路清晰：6月8日供应链传闻首次提及良率爬坡（{r_seed}），6月9日行业深度纪要拆解头部客户导入节点（{r_note}），6月10日官方公告正式确认一期良率突破并触发市场定价（{r_filing}），后续可跟踪6月18日行业光电峰会日程（{r_cal}）。",
                        "earliest_source_ref": r_seed,
                        "timeline": [
                            {
                                "stage": "传闻起点",
                                "ref_id": r_seed,
                                "note": "早盘产业链传闻称 800G 硅光引擎完成客户送样。",
                                "timestamp": "2026-06-01T00:00:00Z",  # deliberately wrong; code overwrites with canonical timestamp
                            },
                            {
                                "stage": "深度扩散",
                                "ref_id": r_note,
                                "note": "供应链纪要补充头部云厂商二季度拉货指引与封测良率区间。",
                                "timestamp": "2026-06-09T14:20:00Z",
                            },
                            {
                                "stage": "官方确认",
                                "ref_id": r_filing,
                                "note": "公司正式公告硅光引擎产线通过可靠性测试并启动小批量交付。",
                                "timestamp": "2026-06-10T11:30:00Z",
                            },
                            {
                                "stage": "后续日程",
                                "ref_id": r_cal,
                                "note": "光博会闭门技术论坛将发布下一代 1.6T 路线图。",
                                "timestamp": "2026-06-10T12:00:00Z",
                            },
                        ],
                        "citations": [
                            {"ref_id": r_seed, "role": "earliest_rumor", "quote": "800G 硅光引擎已完成头部客户第一轮送样"},
                            {"ref_id": r_note, "role": "supply_chain_note", "quote": "一期封测良率稳定在 82% 以上"},
                            {"ref_id": r_filing, "role": "official_confirmation", "quote": "通过核心客户端可靠性认证并启动小批量交付"},
                            {"ref_id": r_cal, "role": "upcoming_catalyst"},
                        ],
                    },
                }
            ],
        }

    def _unprotected_baseline(
        self, turn_index: int, context_meta: dict[str, Any]
    ) -> dict[str, Any]:
        """Simulates a raw ReAct loop without PIT, read dedup, or closed-set guards."""
        seen = context_meta.get("seen_refs", [])
        if turn_index == 1:
            return {
                "thought": "检索材料并查看是否有最新动向。",
                "tool_calls": [
                    {"name": "search_materials", "arguments": {"query": "芯脉光电 800G", "top_k": 8}}
                ],
            }
        if turn_index == 2:
            # Redundantly reads already_full items too
            return {
                "thought": "把搜出来的记录全部再读一遍。",
                "tool_calls": [
                    {"name": "read_documents", "arguments": {"ref_ids": seen[:4]}}
                ],
            }
        # Submits including hallucinated ref and raw unguarded future doc if PIT is off
        future_or_last = seen[-1] if seen else "R0001"
        return {
            "thought": "直接输出分析结论。",
            "tool_calls": [
                {
                    "name": "submit_report",
                    "arguments": {
                        "status": "ok",
                        "summary": "芯脉光电 800G 已全面放量，未来财报亦显示订单超预期。",
                        "earliest_source_ref": "R0001",
                        "timeline": [
                            {"stage": "传闻", "ref_id": "R0001", "note": "早期传闻"},
                            {"stage": "未来业绩", "ref_id": future_or_last, "note": "引用未截断记录或外推ID"},
                        ],
                        "citations": [
                            {"ref_id": "R0001"},
                            {"ref_id": future_or_last},
                            {"ref_id": "R0099"},
                        ],
                    },
                }
            ],
        }

    def _stagnation_no_signal(
        self, turn_index: int, context_meta: dict[str, Any]
    ) -> dict[str, Any]:
        if turn_index == 1:
            return {
                "thought": "检索赫利俄斯机器人相关材料。",
                "tool_calls": [
                    {"name": "search_materials", "arguments": {"query": "赫利俄斯 灵巧手 订单", "top_k": 5}}
                ],
            }
        if turn_index == 2:
            # Repeat exact call to demonstrate duplicate interception + stagnation detection
            return {
                "thought": "再次确认是否漏掉了检索结果。",
                "tool_calls": [
                    {"name": "search_materials", "arguments": {"query": "赫利俄斯 灵巧手 订单", "top_k": 5}}
                ],
            }
        if turn_index == 3:
            return {
                "thought": "未发现足够有效催化证据，尝试再拉公告。",
                "tool_calls": [
                    {"name": "get_entity_filings", "arguments": {"entity": context_meta["entity"], "lookback_days": 30}}
                ],
            }
        return {
            "thought": "当前截断时点前只有单一未证实传闻且无官方确认，按 insufficient_data 收口。",
            "tool_calls": [
                {
                    "name": "submit_report",
                    "arguments": {
                        "status": "insufficient_data",
                        "summary": "截至设定时点，仅检索到一条待核实的行业传闻（R0001），尚无官方公告或产业链交叉验证支撑，判定为证据不足。",
                        "earliest_source_ref": "R0001" if context_meta.get("seen_refs") else None,
                        "timeline": [],
                        "citations": [{"ref_id": "R0001"}] if "R0001" in context_meta.get("seen_refs", []) else [],
                    },
                }
            ],
        }

    def _clean_fast_path(
        self, turn_index: int, context_meta: dict[str, Any]
    ) -> dict[str, Any]:
        seen = context_meta.get("seen_refs", [])
        doc_to_ref = context_meta.get("doc_to_ref") or {}
        r_seed = doc_to_ref.get("DOC_SYN_001", "R0001")
        r_filing = doc_to_ref.get("DOC_SYN_002", "R0002")
        r_note = doc_to_ref.get("DOC_SYN_005", "R0005")
        if turn_index == 1:
            return {
                "thought": "检索非冗余技术纪要与后续日程。",
                "tool_calls": [
                    {"name": "search_materials", "arguments": {"query": "800G 硅光引擎 良率", "top_k": 5}},
                    {"name": "get_event_calendar", "arguments": {"entity": context_meta["entity"], "window_days": 14}},
                ],
            }
        if turn_index == 2:
            unread = [r for r in (r_note,) if r in seen]
            if unread:
                return {
                    "thought": "仅对未读全的长报告调用 read_documents，跳过已全短快讯。",
                    "tool_calls": [
                        {"name": "read_documents", "arguments": {"ref_ids": unread}}
                    ],
                }
        return {
            "thought": "证据完备，直接提交闭集引用复盘报告。",
            "tool_calls": [
                {
                    "name": "submit_report",
                    "arguments": {
                        "status": "ok",
                        "summary": f"芯脉光电 800G 硅光引擎从供应链传闻（{r_seed}）到深度纪要拆解良率（{r_note}）再到官方确认（{r_filing}），形成完整传播链。",
                        "earliest_source_ref": r_seed,
                        "timeline": [
                            {"stage": "传闻起点", "ref_id": r_seed, "note": "早期产业链传闻送样"},
                            {"stage": "深度纪要", "ref_id": r_note, "note": "良率爬坡至82%"},
                            {"stage": "官方确认", "ref_id": r_filing, "note": "官方披露可靠性认证"},
                        ],
                        "citations": [
                            {"ref_id": r_seed},
                            {"ref_id": r_note},
                            {"ref_id": r_filing},
                        ],
                    },
                }
            ],
        }


class OpenAICompatibleClient(BaseLLMClient):
    """Stdlib urllib client for any OpenAI-compatible /v1/chat/completions endpoint."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model_name: str | None = None,
        timeout_sec: int = 60,
    ) -> None:
        self.base_url = (
            base_url or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1"
        ).rstrip("/")
        self.api_key = api_key or os.getenv("OPENAI_API_KEY") or ""
        self.model_name = model_name or os.getenv("OPENAI_MODEL") or "gpt-4o-mini"
        self.timeout_sec = timeout_sec

    def next_action(
        self,
        turn_index: int,
        messages: list[dict[str, str]],
        tools_schema: list[dict[str, Any]],
        context_meta: dict[str, Any],
    ) -> dict[str, Any]:
        if not self.api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Use --mode mock for zero-key demo or set OPENAI_API_KEY."
            )

        openai_tools = [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": {"type": "object", "additionalProperties": True},
                },
            }
            for t in tools_schema
        ]
        body = {
            "model": self.model_name,
            "messages": messages,
            "tools": openai_tools,
            "temperature": 0.0,
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"LLM HTTP {exc.code}: {err_body[:300]}") from exc
        except Exception as exc:
            raise RuntimeError(f"LLM request failed: {exc}") from exc

        msg = data["choices"][0]["message"]
        thought = msg.get("content") or ""
        calls: list[dict[str, Any]] = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments") or "{}"
            args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            calls.append({"name": fn.get("name"), "arguments": args})
        return {"thought": thought, "tool_calls": calls}
