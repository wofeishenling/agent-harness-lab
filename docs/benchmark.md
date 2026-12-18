# Benchmark: Raw ReAct Baseline vs. Agent Harness

- Cutoff: `2026-06-10T12:00:00Z`
- Script: `python -m agent_harness.cli eval`

| 评测维度 | Raw ReAct (无护栏基线) | Agent Harness (本项目) | 说明 |
| --- | ---: | ---: | --- |
| 闭集引用准确率 (`tools.seen`) | 66.7% | **100.0%** | 拦截 `R0099` 等未见编号外推并单轮自修复 |
| 未来数据泄漏率 (`created_at > cutoff`) | 100.0% | **0.0%** | 工具层强制 PIT 时点截断 |
| 轨迹契约通过率 (Schema + 引用) | 0.0% | **100.0%** | 区分正常结论 / `insufficient_data` / `model_error` |
| 已全文档冗余重读拦截 | 10 次放行 | **0 次放行（拦截 1 次）** | `already_full=true` 禁止再调 `read_documents` |
| 滚动 2 轮折叠 Token 节省 | 0.0% (8620 tok) | **5.9% (8529/9064 tok)** | 最近 2 轮保留原文，更早轮次折叠为单行 |
| 同批次确定性重放命中 (`batch_hash`) | 0.0% | **100.0%** | SQLite 缓存命中零成本回放 |
