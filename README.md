# agent-harness-lab

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](#30-秒零密钥运行)
[![Zero Dependencies](https://img.shields.io/badge/Dependencies-Stdlib%20Only-10B981)](#项目结构)
[![License: MIT](https://img.shields.io/badge/License-MIT-64748B)](LICENSE)

> **一个零外部依赖的轻量 ReAct Agent Harness 与离线轨迹回放诊断台**——专注解决长链路 Context 超窗、数据库 ID 外推编造、历史回测未来信息泄漏（Point-in-Time）、已读短文档重复拉取，以及过程校验后的 SFT/DPO 训练轨迹沉淀。

![agent-lab 7步全流程交互演示](docs/assets/agent_lab_demo.gif)

---

## 为什么不套重框架，自己写 Harness？

在面向事实溯源、事件复盘和时序回测的生产场景里，通用 Agent 框架往往很难直接兜住五个工程细节：

1. **中文 Token 密度估算失真**：按常规英文 `3~4 chars/token` 估算中文正文与密集标题行，请求很容易在长链路后期突然顶穿上下文窗口。
2. **上下文默默截断丢失关键证据**：硬塞不进预算时悄悄截断末尾文本，模型并不知道自己漏看了什么，结果继续推理跑偏。
3. **原始自增 ID 诱导引用编造**：把存在空洞的数据库自增 ID 直接喂给模型，模型会按数字规律外推根本不存在的编号；即使存在，也可能写错来源或时间戳。
4. **回测混入未来信息**：只要底层检索工具少加一个 `created_at <= cutoff` 截断，历史时点复盘就会变成事后诸葛亮。
5. **长链路工具返包膨胀与报错不收敛**：既需要控制旧轮次返包占用的 Token，又要在 JSON/引用报错时只允许带错误诊断修一次，并且把`正常结论 / 证据不足 / 模型报错`拆干净。

`agent-harness-lab` 用纯粹、可读、可单步调试的 Python 标准库实现了完整 Harness 内核，并配套单个离线 HTML 诊断页（`web/agent_lab.html`），打开浏览器即可逐轮解剖整条轨迹。

---

## 系统架构

```mermaid
flowchart LR
    U[Query + Entity + PIT Cutoff] --> T0[Turn 0 预加载: 种子 + 近30天公告]
    T0 --> PIT[工具层 PIT 截断: created_at <= cutoff]
    PIT --> CTX[4-Layer 上下文构建器<br/>正文1.45 / 标题1.25 字/tok + OverflowGap]
    CTX --> LOOP[ReAct 受控循环 max_turns=8<br/>滚动2轮完整 + 早期轮次单行折叠]
    LOOP --> TOOLS[5 类受控工具<br/>search / read / filings / calendar / submit]
    TOOLS --> GUARD[护栏校验与拦截<br/>闭集 R0001 白名单 + 已全防重读 + 停滞检测 + 1次自修复]
    GUARD -->|batch_hash 缓存| SQL[(SQLite 确定性重放库)]
    SQL --> UI[web/agent_lab.html 离线诊断回放台]
    SQL --> EXP[ProcessVerifiedExporter<br/>SFT 多轮轨迹 + DPO 自修复偏好对]
```

---

## 离线诊断回放台截图（`agent-lab`）

### 1. 轨迹解剖、4 层预算与护栏拦截视图
> 支持逐轮点选 Turn 0–N，查看四层 Token 占比、Overflow Gap 显式缺口、`already_full` 防重读拦截、闭集引用 `R0001..R0006` 校验与硬事实代码覆写计数。

![轨迹诊断与护栏视图](docs/assets/agent_lab_overview.png)

### 2. 基线消融评测与 SFT / DPO 数据沉淀视图
> 直接对比 Raw ReAct 基线与 Agent Harness 的引用准确率、PIT 泄漏率、冗余重读与 Token 节省，并预览清洗后的多轮 SFT 与自修复 DPO 样本。

![评测对比与 SFT/DPO 导出视图](docs/assets/agent_lab_export.png)

---

## 核心工程机制一览

| 模块 | 实现文件 | 解决的问题与具体做法 |
| --- | --- | --- |
| **中文校准估算 & 4 层窗口** | [`agent_harness/budget.py`](agent_harness/budget.py) | 区分正文（`1.45` 字/tok）与密集标题（`1.25` 字/tok）；拆成 `system / hot / working_turns / scratchpad` 四层，Hot 层装不下不悄悄截断，而是抛出 `OverflowGap` 明确报告缺口 |
| **滚动 2 轮工具结果折叠** | [`agent_harness/budget.py`](agent_harness/budget.py) | 只保留最近 2 轮完整工具返回，更早轮次折叠为单行摘要，抑制多轮检索导致的 Prompt Token 膨胀 |
| **Point-in-Time 时点隔离** | [`agent_harness/guardrails.py`](agent_harness/guardrails.py) | 全部查询入口统一过 `PITFilter`，严格限制 `created_at <= cutoff`，阻断未来新闻/公告混入历史复盘 |
| **闭集引用 & 硬事实覆写** | [`agent_harness/guardrails.py`](agent_harness/guardrails.py) | 暴露给模型的文档按出现顺序绑定闭集标签（`R0001`..`R00NN`），提交时校验必须在 `tools.seen` 内，并由代码从原表覆写标题、时间与出处等硬事实 |
| **已全防重读 & 单次自修复** | [`agent_harness/tools.py`](agent_harness/tools.py), [`engine.py`](agent_harness/engine.py) | Turn 0 预加载减少空转；短文档自动标记 `already_full=true`（已全），再次 `read_documents` 会被护栏拦截；提交校验失败最多带诊断报错自修复一次，明确区分 `ok / insufficient_data / no_signal / model_error` |
| **确定性重放 & SFT/DPO 导出** | [`agent_harness/replay.py`](agent_harness/replay.py), [`exporter.py`](agent_harness/exporter.py) | 基于 `query + entity + cutoff + contract + context + model + corpus_fingerprint` 生成 `batch_hash` 写入 SQLite 实现确定性重放；基于过程校验（含自修复对比）导出标准多轮 SFT 与 DPO `.jsonl` |

---

## Baseline vs. Agent Harness 实测对比

以下命令在同一套合成图文/供应链语料与 PIT 截断边界上运行可复现对比（可通过 `python -m agent_harness.cli eval --out docs/benchmark.md` 重新生成）：

<!-- BENCHMARK_START -->
| 评测维度 | Raw ReAct (无护栏基线) | Agent Harness (本项目) | 说明 |
| --- | ---: | ---: | --- |
| 闭集引用准确率 (`tools.seen`) | 66.7% | **100.0%** | 拦截 `R0099` 等未见编号外推并单轮自修复 |
| 未来数据泄漏率 (`created_at > cutoff`) | 100.0% | **0.0%** | 工具层强制 PIT 时点截断 |
| 轨迹契约通过率 (Schema + 引用) | 0.0% | **100.0%** | 区分正常结论 / `insufficient_data` / `model_error` |
| 已全文档冗余重读拦截 | 10 次放行 | **0 次放行（拦截 1 次）** | `already_full=true` 禁止再调 `read_documents` |
| 滚动 2 轮折叠 Token 节省 | 0.0% (8620 tok) | **5.9% (8529/9064 tok)** | 最近 2 轮保留原文，更早轮次折叠为单行 |
| 同批次确定性重放命中 (`batch_hash`) | 0.0% | **100.0%** | SQLite 缓存命中零成本回放 |
<!-- BENCHMARK_END -->

---

## 30 秒零密钥运行

项目**不依赖任何第三方 pip 包**，自带确定性 `ScriptedDemoLLM` 模拟模式（无 API Key 也能跑完整护栏拦截、自修复与导出链路），同时支持切换真实 OpenAI 兼容接口。

```bash
# 1. 运行全套单元测试（12 项核心护栏、预算、PIT、重放与导出校验）
python -m unittest discover -s tests -v

# 2. 一键运行演示：生成完整轨迹、验证 SQLite 重放命中、导出 SFT/DPO、刷新诊断页数据
python -m agent_harness.cli demo --embed-html web/agent_lab.html

# 3. 运行 Baseline vs. Harness 消融评测
python -m agent_harness.cli eval --out docs/benchmark.md --json-out docs/benchmark.json

# 4. 打开离线轨迹诊断回放台（Windows）
start web/agent_lab.html
```

### 接入真实 OpenAI 兼容模型运行

```bash
# 设置环境变量后切到 --mode openai
export OPENAI_BASE_URL="https://api.openai.com/v1"
export OPENAI_API_KEY="sk-..."
export OPENAI_MODEL="gpt-4o-mini"

python -m agent_harness.cli run \
  --mode openai \
  --entity SynSemi \
  --cutoff 2026-06-10T12:00:00Z \
  --query "复盘芯脉光电 800G 硅光引擎催化链路" \
  --db exports/traces.db
```

---

## 项目结构

```text
agent-harness-lab/
├── agent_harness/
│   ├── __init__.py       # 对外暴露的核心引擎与护栏组件
│   ├── types.py          # Document / TurnRecord / TraceRecord 等数据结构
│   ├── budget.py         # 4 层上下文构建、中文校准 Token 估算、滚动 2 轮折叠
│   ├── guardrails.py     # PIT 截断、闭集引用 R0001、硬事实覆写、重复/已全拦截
│   ├── tools.py          # 5 类受控工具与 PIT 语料存储
│   ├── replay.py         # batch_hash 确定性指纹与 SQLite 轨迹库
│   ├── llm.py            # Zero-key ScriptedDemoLLM + stdlib OpenAICompatibleClient
│   ├── engine.py         # ReActHarnessEngine 主控循环与单次自修复
│   ├── exporter.py       # 过程校验 SFT 多轮数据 + DPO 偏好对导出
│   ├── fixtures.py       # 100% 脱敏合成中英混合科研/供应链语料
│   ├── eval.py           # Raw ReAct 基线 vs. Harness 对比脚本
│   └── cli.py            # CLI 入口 (demo / eval / export / run)
├── web/
│   └── agent_lab.html    # 单文件离线轨迹回放诊断页
├── tests/
│   └── test_harness.py   # 12 项 stdlib unittest 单元测试
├── docs/                 # benchmark 输出、演示动图 (agent_lab_demo.gif) 与 UI 截图
└── scripts/
    ├── build_demo_gif.py       # 零依赖 7 幕全流程演示动图生成脚本 (Chrome + FFmpeg)
    └── verify_and_publish.ps1  # 一键单测、截图、刷新 README 与发布脚本
```

---

## Author

**蔡旭强 (Xuqiang Cai)** · AI Agent & LLM 工程师（杭州）
- GitHub: [wofeishenling](https://github.com/wofeishenling)
- Email: `wofeishenling@hotmail.com`
