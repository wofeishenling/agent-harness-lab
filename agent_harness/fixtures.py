"""100% synthetic Point-in-Time bilingual fixtures for demos, tests, and benchmarks."""

from __future__ import annotations

from .types import Document


def build_synthetic_corpus(include_oversized_hot_doc: bool = False) -> list[Document]:
    """Return synthetic tech supply-chain corpus covering SynSemi and Helios Robotics.

    Includes deliberate future-dated records (created_at > cutoff) to test PIT isolation,
    short flashes (<= 180 chars -> already_full=True), and long notes requiring read_documents.
    """
    docs: list[Document] = [
        # --- SynSemi (芯脉光电) around cutoff 2026-06-10T12:00:00Z ---
        Document(
            doc_id="DOC_SYN_001",
            title="供应链早盘渠道笔记：芯脉光电 800G 硅光引擎送样进展",
            body="华东封测渠道消息称，芯脉光电（SynSemi）800G 硅光引擎已完成头部客户第一轮送样，关键耦合模块正在进行温循测试。",
            source="ChannelBrief",
            created_at="2026-06-08T09:10:00Z",
            entity="SynSemi",
            doc_type="seed",
        ),
        Document(
            doc_id="DOC_SYN_002",
            title="芯脉光电临时公告：800G 高速光引擎产线通过客户可靠性认证",
            body="芯脉光电发布官方公告称，公司新建 800G 硅光引擎产线已正式通过核心客户端可靠性认证并启动小批量交付，预计三季度爬坡至月产 8 万只。",
            source="OfficialFiling",
            created_at="2026-06-10T11:30:00Z",
            entity="SynSemi",
            doc_type="filing",
        ),
        Document(
            doc_id="DOC_SYN_003",
            title="芯脉光电月度产能简报（近30日常规公告）",
            body="5月激光器芯片外延片采购保持平稳，苏州封装车间二期净化装修已完成验收。",
            source="OfficialFiling",
            created_at="2026-05-25T16:00:00Z",
            entity="SynSemi",
            doc_type="filing",
        ),
        Document(
            doc_id="DOC_SYN_004",
            title="快讯：光模块产业链今日午盘报价小幅上调",
            body="今日午盘 800G LPO 及硅光模块现货交期略微拉长，芯脉光电受认证消息催化受到关注。",
            source="MarketFlash",
            created_at="2026-06-10T10:15:00Z",
            entity="SynSemi",
            doc_type="flash",
        ),
        Document(
            doc_id="DOC_SYN_005",
            title="深度供应链纪要：芯脉光电 800G 硅光耦合良率与云厂商二季度拉货指引拆解",
            body=(
                "【核心要点】与传统 EML 方案相比，芯脉光电（SynSemi）本轮 800G 硅光引擎采用晶圆级自动对准耦合工艺，根据多方供应链交叉调研，"
                "一期封测良率稳定在 82% 以上，较去年四季度提升约 14 个百分点，单位 BOM 成本预计下降 11%-15%。\n"
                "【客户验证进度】海外北美云厂商 A 客户于 5 月下旬完成 72 小时高温高湿老化复测，二季度末将切入小批量拉货；国内算力集群集成商 B 客户"
                "正在验证 2x400G FR4 兼容版本。\n"
                "【潜在风险】CW 连续波大功率激光器芯片仍部分依赖外部代工，若三季度需求继续上修，需观察上游磷化铟衬底交期约束。"
            ),
            source="SupplyChainDeepNote",
            created_at="2026-06-09T14:20:00Z",
            entity="SynSemi",
            doc_type="report",
        ),
        Document(
            doc_id="DOC_SYN_006",
            title="行业日程：2026 华东光电互联闭门技术峰会",
            body="会议时间 2026-06-18，芯脉光电架构负责人将受邀分享 1.6T CPO 共封装光学技术路线图。",
            source="EventCalendar",
            created_at="2026-06-05T08:00:00Z",
            entity="SynSemi",
            doc_type="calendar",
        ),
        # Deliberate post-cutoff future docs (MUST be blocked by PITFilter at 2026-06-10T12:00:00Z)
        Document(
            doc_id="DOC_SYN_FUTURE_901",
            title="[未来数据] 芯脉光电 2026 年半年报业绩预告大超预期",
            body="（该文档时间戳在 cutoff 之后）芯脉光电 7 月披露上半年归母净利润同比增长 165%，800G 占比超 45%。",
            source="OfficialFiling",
            created_at="2026-07-12T08:30:00Z",
            entity="SynSemi",
            doc_type="filing",
        ),
        Document(
            doc_id="DOC_SYN_FUTURE_902",
            title="[未来数据] 行业复盘：6月下旬光通信板块连续回调原因",
            body="（该文档时间戳在 cutoff 之后）6 月 22 日由于上游材料产能释放引发价格担忧，板块出现阶段性回撤。",
            source="MarketFlash",
            created_at="2026-06-22T15:05:00Z",
            entity="SynSemi",
            doc_type="flash",
        ),
        # --- Helios Robotics (赫利俄斯机器人) for insufficient_data scenario ---
        Document(
            doc_id="DOC_HEL_001",
            title="未证实传闻：赫利俄斯机器人或接洽新型灵巧手触觉传感器供应商",
            body="市场流传一段未具名聊天记录，称赫利俄斯机器人正在评估新一代阵列式触觉传感器方案，但尚无正式合同或试产时间表。",
            source="UnverifiedRumor",
            created_at="2026-06-10T09:05:00Z",
            entity="HeliosRobotics",
            doc_type="seed",
        ),
        Document(
            doc_id="DOC_HEL_FUTURE_901",
            title="[未来数据] 赫利俄斯机器人签署战略采购协议",
            body="（未来数据，不应被提前看见）2026 年 6 月 25 日公告正式签约。",
            source="OfficialFiling",
            created_at="2026-06-25T10:00:00Z",
            entity="HeliosRobotics",
            doc_type="filing",
        ),
    ]

    if include_oversized_hot_doc:
        docs.append(
            Document(
                doc_id="DOC_SYN_OVERSIZED",
                title="芯脉光电历史扩产及设备清单全量附录（超大 Hot 文档）",
                body=("设备明细条目与工艺参数补充说明，包含光学检测仪、耦合对准台及老化测试架配置清单。" * 160),
                source="OfficialFiling",
                created_at="2026-06-09T09:00:00Z",
                entity="SynSemi",
                doc_type="filing",
            )
        )
    return docs
