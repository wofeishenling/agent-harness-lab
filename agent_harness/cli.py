"""Command-line entry point for demo, eval, export, and single-run execution."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .engine import HarnessConfig, ReActHarnessEngine
from .eval import render_benchmark_markdown, write_benchmark_reports
from .exporter import ProcessVerifiedExporter
from .fixtures import build_synthetic_corpus
from .llm import OpenAICompatibleClient, ScriptedDemoLLM
from .replay import SQLiteTraceStore
from .tools import PITCorpusStore

EMBED_START = "/*__EMBEDDED_DATA_START__*/"
EMBED_END = "/*__EMBEDDED_DATA_END__*/"


def _inject_into_html(html_path: Path, payload: dict[str, Any]) -> None:
    if not html_path.exists():
        raise FileNotFoundError(f"HTML file not found: {html_path}")
    text = html_path.read_text(encoding="utf-8")
    start_idx = text.find(EMBED_START)
    end_idx = text.find(EMBED_END)
    if start_idx == -1 or end_idx == -1 or end_idx <= start_idx:
        raise ValueError(
            f"Missing {EMBED_START} ... {EMBED_END} markers in {html_path}"
        )
    replacement = (
        f"{EMBED_START}\n"
        f"window.__AGENT_LAB_DATA__ = {json.dumps(payload, ensure_ascii=False, indent=2)};\n"
        f"{EMBED_END}"
    )
    updated = text[:start_idx] + replacement + text[end_idx + len(EMBED_END) :]
    html_path.write_text(updated, encoding="utf-8")


def cmd_demo(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    db_path = root / "exports" / "traces.db"
    if db_path.exists():
        db_path.unlink()

    store = PITCorpusStore(build_synthetic_corpus())
    trace_store = SQLiteTraceStore(db_path)
    cfg = HarnessConfig()

    # Scenario 1: Flagship demo with PIT cutoff + already_full read block + R0099 self-repair + hard-fact overwrite
    eng1 = ReActHarnessEngine(
        store=store,
        llm=ScriptedDemoLLM("demo_full_guardrails"),
        trace_store=trace_store,
        config=cfg,
    )
    trace_main = eng1.run(
        query="复盘芯脉光电 800G 硅光引擎行情触发前后的传播路径、最早出处与官方确认节点",
        entity="SynSemi",
        cutoff="2026-06-10T12:00:00Z",
        use_cache=True,
    )
    # Second run demonstrates deterministic replay hit from SQLite batch_hash
    trace_replay = eng1.run(
        query="复盘芯脉光电 800G 硅光引擎行情触发前后的传播路径、最早出处与官方确认节点",
        entity="SynSemi",
        cutoff="2026-06-10T12:00:00Z",
        use_cache=True,
    )

    # Scenario 2: Stagnation / insufficient_data taxonomy
    eng2 = ReActHarnessEngine(
        store=store,
        llm=ScriptedDemoLLM("stagnation_no_signal"),
        trace_store=trace_store,
        config=cfg,
    )
    trace_insuff = eng2.run(
        query="核查赫利俄斯机器人新型灵巧手供应商传闻是否有官方实锤",
        entity="HeliosRobotics",
        cutoff="2026-06-10T12:00:00Z",
        use_cache=True,
    )

    sft_rows = ProcessVerifiedExporter.export_sft([trace_main])
    dpo_rows = ProcessVerifiedExporter.export_dpo([trace_main])

    ProcessVerifiedExporter.write_jsonl(sft_rows, root / "exports" / "sft_sample.jsonl")
    ProcessVerifiedExporter.write_jsonl(dpo_rows, root / "exports" / "dpo_sample.jsonl")

    eval_summary = write_benchmark_reports(
        root / "docs" / "benchmark.md", root / "docs" / "benchmark.json"
    )

    bundle = {
        "generated_at": trace_main.created_at,
        "traces": [trace_main.to_dict(), trace_insuff.to_dict()],
        "replay_check": {
            "batch_hash": trace_replay.batch_hash,
            "replay_hit": trace_replay.replay_hit,
        },
        "eval": eval_summary,
        "sft_sample": sft_rows,
        "dpo_sample": dpo_rows,
    }

    sample_json_path = root / "web" / "sample_trace.json"
    sample_json_path.parent.mkdir(parents=True, exist_ok=True)
    sample_json_path.write_text(
        json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if args.embed_html:
        _inject_into_html(Path(args.embed_html), bundle)

    trace_store.close()
    print(f"[demo] Main trace: {trace_main.trace_id} | status={trace_main.outcome.status}")
    print(
        f"[demo] Replay verify: batch_hash={trace_replay.batch_hash} replay_hit={trace_replay.replay_hit}"
    )
    print(
        f"[demo] Exported {len(sft_rows)} SFT trace(s) and {len(dpo_rows)} DPO pair(s) into {root / 'exports'}"
    )
    print(f"[demo] Wrote sample bundle -> {sample_json_path}")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    summary = write_benchmark_reports(args.out, args.json_out)
    print(render_benchmark_markdown(summary))
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    store = SQLiteTraceStore(args.db)
    traces = store.list_traces(limit=200)
    store.close()
    sft_rows = ProcessVerifiedExporter.export_sft(traces)
    dpo_rows = ProcessVerifiedExporter.export_dpo(traces)
    out_dir = Path(args.out_dir)
    ProcessVerifiedExporter.write_jsonl(sft_rows, out_dir / "sft.jsonl")
    ProcessVerifiedExporter.write_jsonl(dpo_rows, out_dir / "dpo.jsonl")
    print(f"[export] Exported {len(sft_rows)} SFT rows, {len(dpo_rows)} DPO pairs -> {out_dir}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    store = PITCorpusStore(build_synthetic_corpus())
    trace_store = SQLiteTraceStore(args.db) if args.db else None
    llm = (
        ScriptedDemoLLM(args.scenario)
        if args.mode == "mock"
        else OpenAICompatibleClient(model_name=args.model)
    )
    engine = ReActHarnessEngine(
        store=store, llm=llm, trace_store=trace_store, config=HarnessConfig()
    )
    trace = engine.run(
        query=args.query,
        entity=args.entity,
        cutoff=args.cutoff,
        use_cache=not args.no_cache,
    )
    if trace_store is not None:
        trace_store.close()
    print(json.dumps(trace.to_dict(), ensure_ascii=False, indent=2))
    return 0 if trace.outcome.status != "model_error" else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agent_harness")
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run zero-key demo, eval, SFT/DPO export, and embed UI data.")
    p_demo.add_argument("--root", default=".", help="Project root directory.")
    p_demo.add_argument("--embed-html", default="web/agent_lab.html", help="HTML file to update with fresh bundle.")
    p_demo.set_defaults(func=cmd_demo)

    p_eval = sub.add_parser("eval", help="Run Baseline vs Harness evaluation benchmark.")
    p_eval.add_argument("--out", default="docs/benchmark.md", help="Markdown output path.")
    p_eval.add_argument("--json-out", default="docs/benchmark.json", help="JSON output path.")
    p_eval.set_defaults(func=cmd_eval)

    p_exp = sub.add_parser("export", help="Export SFT & DPO JSONL from SQLite trace store.")
    p_exp.add_argument("--db", default="exports/traces.db", help="SQLite trace DB path.")
    p_exp.add_argument("--out-dir", default="exports", help="Output directory.")
    p_exp.set_defaults(func=cmd_export)

    p_run = sub.add_parser("run", help="Run a single ReAct harness trace.")
    p_run.add_argument("--mode", choices=["mock", "openai"], default="mock")
    p_run.add_argument("--scenario", default="demo_full_guardrails")
    p_run.add_argument("--model", default=None)
    p_run.add_argument("--entity", default="SynSemi")
    p_run.add_argument("--cutoff", default="2026-06-10T12:00:00Z")
    p_run.add_argument("--query", default="复盘芯脉光电 800G 硅光引擎催化链路")
    p_run.add_argument("--db", default=None)
    p_run.add_argument("--no-cache", action="store_true")
    p_run.set_defaults(func=cmd_run)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
