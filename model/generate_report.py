#!/usr/bin/env python3
"""Generate a Word experiment report for household power forecasting homework."""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt


ROOT = Path(__file__).resolve().parent
OUT_PATH = ROOT / "outputs" / "实验报告_家庭用电预测.docx"
FIG_DIR = ROOT / "outputs" / "compare_seed456"
WEATHER_IMG = Path(
    "/backup/home/sunhm/.cursor/projects/backup-home-sunhm-code1/assets/"
    "c__Users_____AppData_Roaming_Cursor_User_workspaceStorage_65c19d594257919d338c62ddf61c6775_"
    "images_82dc4c44-035c-49df-9763-e2cf001883d5-a2797d76-2fef-4640-a19a-857a70a85c7a.png"
)


def set_run_font(run, name_cn: str = "宋体", name_en: str = "Times New Roman", size: int = 12, bold: bool = False):
    run.bold = bold
    run.font.size = Pt(size)
    run.font.name = name_en
    r = run._element
    r.rPr.rFonts.set(qn("w:eastAsia"), name_cn)


def add_heading_cn(doc: Document, text: str, level: int = 1):
    p = doc.add_heading(text, level=level)
    for run in p.runs:
        set_run_font(run, name_cn="黑体", size=16 if level == 1 else 13, bold=True)
    return p


def add_para(doc: Document, text: str, first_line_indent: bool = True, size: int = 12):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    pf.space_after = Pt(6)
    if first_line_indent:
        pf.first_line_indent = Cm(0.74)
    run = p.add_run(text)
    set_run_font(run, size=size)
    return p


def add_caption(doc: Document, text: str):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p.paragraph_format
    pf.space_before = Pt(4)
    pf.space_after = Pt(10)
    run = p.add_run(text)
    set_run_font(run, size=10)
    return p


def add_code(doc: Document, text: str):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.left_indent = Cm(0.5)
    pf.space_before = Pt(4)
    pf.space_after = Pt(8)
    run = p.add_run(text)
    set_run_font(run, name_cn="宋体", name_en="Consolas", size=9)
    return p


def set_cell_text(cell, text: str, bold: bool = False, size: int = 10):
    cell.text = ""
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    set_run_font(run, size=size, bold=bold)


def add_table(doc: Document, headers: list[str], rows: list[list[str]]):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    for j, h in enumerate(headers):
        set_cell_text(table.rows[0].cells[j], h, bold=True, size=10)
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            set_cell_text(table.rows[i + 1].cells[j], val, size=10)
    doc.add_paragraph()
    return table


def add_figure(doc: Document, path: Path, caption: str, width_in: float = 5.9):
    if not path.exists():
        add_para(doc, f"[缺少图片：{path}]", first_line_indent=False)
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.add_picture(str(path), width=Inches(width_in))
    add_caption(doc, caption)


def build_report() -> Path:
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Cm(2.4)
    section.bottom_margin = Cm(2.4)
    section.left_margin = Cm(2.4)
    section.right_margin = Cm(2.4)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = title.add_run("家庭用电负荷预测实验报告")
    set_run_font(r, name_cn="黑体", size=22, bold=True)

    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = sub.add_run("基于历史 90 天预测未来 90 / 365 天有功功率")
    set_run_font(r, size=12)

    meta = doc.add_paragraph()
    meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = meta.add_run("模型：LSTM / Transformer / MSTFN  评价指标：MAE、MSE、RMSE、MAPE")
    set_run_font(r, size=11)
    doc.add_paragraph()

    # ===================== 1 =====================
    add_heading_cn(doc, "1. 问题介绍", 1)

    add_heading_cn(doc, "1.1 任务定义", 2)
    add_para(
        doc,
        "本实验面向单户家庭日度有功功率（Global active power）的中长期预测。给定过去 LOOKBACK=90 "
        "天的多变量历史序列，分别训练两套独立模型，预测未来 H=90 天（短期）与 H=365 天（长期）的日用电负荷。"
        "上述“历史窗口→多步未来”设定属于多步超前时间序列预测（multi-step ahead forecasting）问题"
        "[3][4][5]：既可采用直接多输出一次解码整个 horizon，也可讨论迭代策略；本实验对短、长任务均采用"
        "直接多输出（MIMO/并行解码）框架，以避免 365 天迭代误差累积。"
        "预测不依赖未来真实用电量，仅可使用已知日历特征、外生天气协变量，以及由历史构造的无泄漏季节基线 "
        "y_base。评价指标包括 MAE、MSE、RMSE、MAPE；缺失日不计入损失与测试指标。每个模型在 5 个随机种子"
        "（42、123、456、789、2024）上重复实验，报告均值与标准差。",
    )

    add_heading_cn(doc, "1.2 用电数据来源与缺失填补", 2)
    add_para(
        doc,
        "用电数据来自 UCI Machine Learning Repository 的 Individual household electric power consumption "
        "数据集[1]（分钟级记录）。读取后按日统计覆盖率 minute_coverage，并采用分层填补：覆盖率≥95% "
        "用日内时间插值（short_gap）；80%–95% 用前后±7 天同钟点均值回填（weekly）；覆盖率<80% 或全日缺失"
        "则标记为 missing，目标置 NaN、训练评估掩码排除。日聚合后对有功/无功/分项计量求和，电压/电流取日均，"
        "并派生 sub_metering_remainder。",
    )

    add_heading_cn(doc, "1.3 天气数据来源与站际填补", 2)
    add_para(
        doc,
        "天气来自 Météo-France 月度基本气候资料（Données climatologiques de base - mensuelles）[2]，"
        "省份文件覆盖 92、94、75。主站取 FONTENAY（92 省），对主站缺失的降水累计 RR、平均气温 TM 等，"
        "按邻近站优先级级联填补；当月雾天数 NBJBROU 优先使用 92 省站点，不足时参考 94 省"
        "（如 FRESNES、RUNGIS）与 75 省巴黎（PARIS-MONTSOURIS）数据。填补月度序列再按年-月展开到日度特征。",
    )
    add_table(
        doc,
        ["类型", "FONTENAY 原始", "BAGNEUX 填补", "MEUDON 填补", "SURESNES 兜底"],
        [
            ["RR（降水）", "32 个月", "14 个月", "1 个月（2010-07）", "—"],
            ["TM（气温）", "32 个月", "—", "15 个月", "1 个月（2010-08）"],
        ],
    )
    add_caption(doc, "表：FONTENAY 主站 RR/TM 的站际填补来源概览")
    add_table(
        doc,
        ["检验项", "结果说明"],
        [
            ["RR 可靠性", "BAGNEUX–FONTENAY 相关 r=0.956（约 14/16 重叠月）"],
            ["TM 可靠性", "MEUDON–FONTENAY 相关 r=0.998（约 15/16 重叠月）"],
            ["SURESNES 兜底", "2010-08 TM 可用 COLOMBES 等同月 19.7℃ 交叉核对"],
            ["NBJBROU", "级联：92 省站点 → 94（FRESNES/RUNGIS）→ 75（PARIS-MONTSOURIS）"],
        ],
    )
    add_caption(doc, "表：邻近站填补可靠性与雾日数字段来源")
    if WEATHER_IMG.exists():
        add_figure(
            doc,
            WEATHER_IMG,
            "图：天气数据来源与可靠性示意（FONTENAY 为主，邻近站填补）",
            width_in=5.8,
        )

    add_heading_cn(doc, "1.4 数据集划分（训练 / 验证 / 测试）", 2)
    add_para(
        doc,
        "日度全序列按时间顺序使用，不打乱。短期与长期任务使用同一 lookback=90，但预测 horizon 不同"
        "（90→90 与 90→365），对应两类多步预测设定[3][5]。测试块长度亦不同，因此训练样本锚点集合分开构造。",
    )
    add_table(
        doc,
        ["任务", "Horizon", "测试块长度", "测试构造", "验证集", "训练集"],
        [
            [
                "短期",
                "90 天",
                "180=90+90",
                "取全序列末尾 180 天：前 90 为 lookback，后 90 为测试预测窗",
                "训练可用锚点的最后 90 个",
                "测试块之前、且满足 lookback 的全部锚点（去掉验证窗）",
            ],
            [
                "长期",
                "365 天",
                "455=90+365",
                "取全序列末尾 455 天：前 90 为 lookback，后 365 为测试预测窗",
                "训练可用锚点的最后 90 个",
                "测试块之前、且满足 lookback 的全部锚点（去掉验证窗）",
            ],
        ],
    )
    add_para(
        doc,
        "每个锚点样本包含：历史窗口特征 x（功率+日历+天气，90×24）、未来协变量 y_cov（日历+天气，H×16）、"
        "季节基线 y_base（H×1）与目标 y（H×1，带缺失掩码）。短/长任务分别独立标准化与独立训练，"
        "互不共享权重。",
        first_line_indent=True,
    )

    add_heading_cn(doc, "1.5 季节基线", 2)
    add_para(
        doc,
        "y_base 仅用 anchor 之前历史构造：融合往年同日附近类比、lookback 内同星期均值与近期均值"
        "（短期再混入近 7 日水平）。所有模型预测范式统一为 pred = y_base + Δ。",
    )

    # ===================== 2 =====================
    add_heading_cn(doc, "2. 模型", 1)
    add_para(
        doc,
        "三个模型面向同一预测任务，但编码方式与分支结构不同。短/长任务均独立训练。"
        "下面先说明各自使用的数据字段，再介绍结构。",
    )

    add_heading_cn(doc, "2.1 各模型所用数据说明", 2)
    add_para(
        doc,
        "三类模型共享同一特征工程管道与数据划分，输入/输出字段如下（数值特征经训练集统计量标准化）。",
    )
    add_table(
        doc,
        ["数据项", "维度/组成", "用途", "LSTM", "Transformer", "MSTFN"],
        [
            [
                "历史 x",
                "90×24：功率8 + 日历10 + 天气6",
                "编码过去用电与上下文",
                "整段送入 BiLSTM",
                "整段投影后进 Encoder",
                "拆成功率/日历/天气三支路分别编码再融合",
            ],
            [
                "未来 y_cov",
                "H×16：日历10 + 天气6",
                "已知未来协变量（无功率泄漏）",
                "逐步拼入解码器",
                "日历/天气分路编码后融合",
                "未来日历 MLP + 天气 Conv，并可拼近期功率电平",
            ],
            [
                "基线 y_base",
                "H×1，无泄漏季节基线",
                "提供季节水平",
                "残差头输入 + 最终相加",
                "查询融合 + 残差头输入 + 相加",
                "查询融合；pred=y_base+α·trend+β·residual",
            ],
            [
                "目标 y / mask",
                "H×1，缺失日掩码",
                "监督信号",
                "masked Huber+MAE 等",
                "同左（短/长权重不同）",
                "同左（短/长权重不同）",
            ],
        ],
    )
    add_para(
        doc,
        "天气字段为 RR、TM、NBJRR1/5/10、NBJBROU；日历含星期/月/年中日及正余弦编码。"
        "MSTFN 对天气另设 weather_scale（长期更小）；Transformer 亦对未来天气缩放。"
        "LSTM 则将功率与天气拼在同一序列通道中联合学习。",
        first_line_indent=True,
    )

    add_heading_cn(doc, "2.2 模型一：注意力增强 LSTM", 2)
    add_para(
        doc,
        "序列建模采用长短期记忆网络 LSTM[6]，并以 Encoder–Decoder 结构组织历史编码与未来解码"
        "（RNN Encoder–Decoder 思想可参考[7]）。本实验使用双向 LSTM 编码历史，单向 LSTM 解码未来。"
        "解码融合全局注意力、交叉注意力、未来协变量、步嵌入与 y_base，MLP 输出残差。"
        "该结构擅长捕捉序列局部依赖，但对超长季节与异质模态（月天气 vs 日功率）的表达能力相对有限。",
    )
    add_code(
        doc,
        "Algorithm LSTM-Residual\n"
        "  memory,(h,c)<-BiLSTMEncoder(x)  # x: 90×(power+cal+weather)\n"
        "  for t=1..H:\n"
        "      attend<-CrossAttn(y_cov_t, memory)\n"
        "      o_t,(h,c)<-LSTMDecoder([ctx,attend,y_cov_t,step,y_base_t])\n"
        "      pred_t <- y_base_t + MLP([o_t,y_cov_t,y_base_t])",
    )

    add_heading_cn(doc, "2.3 模型二：时序 Transformer", 2)
    add_para(
        doc,
        "第二类模型基于自注意力 Transformer[8]。面向长序列预测，Informer[9]、Autoformer[10] 等研究表明"
        "分解/稀疏注意力有助于长 horizon 建模；本实验采用相对轻量的 Encoder–Decoder 时序 Transformer，"
        "并以并行（非自回归）方式一次输出整个 horizon，对应多输出多步策略[3][4]。"
        "日历与天气分路编码，与 y_base、步嵌入融合为 queries；Decoder 对历史 memory 做交叉注意力，"
        "再经局部卷积细化。短期可关闭振幅钳位，长期保留 soft amp clamp。",
    )
    add_code(
        doc,
        "Algorithm Transformer-Residual\n"
        "  memory<-Encoder(PosEnc(Proj(x)))\n"
        "  queries<-Fuse(CalMLP(cal), WeatherMLP(weather)*s_w, y_base, step)\n"
        "  dec<-Decoder(queries, memory) + local_conv\n"
        "  pred <- y_base + AmpGate(Head([dec, calendar, y_base]))",
    )

    add_heading_cn(doc, "2.4 模型三：MSTFN", 2)
    add_para(
        doc,
        "第三类模型命名为多尺度时序融合网络（MSTFN）。其动机来自：卷积/循环结构在不同感受野上捕捉局部模式"
        "的经验[11]，以及多分辨率 Transformer 在长期预测中分层建模的思路[12]。"
        "实现上，电力支路用 Transformer Encoder，天气支路用多尺度 Conv1d，日历支路用 MLP，再门控融合；"
        "输出拆为趋势 Decoder 与残差支路（注意力 + Conv + LSTM，短期可加直连尖峰头）。"
        "最终 pred = y_base + α·trend + β·residual；长期对偏差 soft clamp、减弱残差与天气权重，抑制夏季塌缩。",
    )
    add_code(
        doc,
        "Algorithm MSTFN\n"
        "  memory<-Fusion(PowerEnc(x_p), WeatherCNN(x_w), CalMLP(x_c))\n"
        "  queries<-Fuse(fut_cal, fut_weather, y_base [, recent_level])\n"
        "  trend<-TrendHead(Decoder(queries,memory))\n"
        "  residual<-ResHead(...);  Delta<-alpha*trend+beta*residual\n"
        "  if long: Delta<-SoftAmpClamp(Delta);  return y_base+Delta",
    )

    add_heading_cn(doc, "2.5 训练设置", 2)
    add_table(
        doc,
        ["项目", "设置"],
        [
            ["优化器", "AdamW + ReduceLROnPlateau；梯度裁剪 1.0"],
            ["批大小 / Epoch", "64 / 最多 80（早停 patience=12）"],
            ["重复实验", "5 seeds；短长任务独立 checkpoint"],
            ["结果目录", "LSTM→experiments/；TF→experiments_2/；MSTFN→experiments_3/"],
        ],
    )

    # ===================== 3 =====================
    add_heading_cn(doc, "3. 结果与分析", 1)
    add_para(
        doc,
        "结果说明以平均绝对误差（MAE）与均方误差（MSE）为主指标。"
        "每个模型在 5 个随机种子（42、123、456、789、2024）上独立完成短、长任务训练与测试，"
        "对五轮结果取算术平均（mean），并报告标准差（std）以评估稳定性："
        "std 越小表示对初始化与随机性越稳健。表中均写为“均值 ± 标准差”。"
        "汇总来源：LSTM（experiments/）、Transformer（experiments_2/）、MSTFN（experiments_3/）。"
        "可视化另选 seed=456，插入 outputs/compare_seed456/ 中 8 张曲线图。",
    )

    add_heading_cn(doc, "3.1 三模型总体对比（MAE / MSE：五轮 mean ± std）", 2)
    add_table(
        doc,
        ["模型", "Short MAE", "Short MSE", "Long MAE", "Long MSE"],
        [
            ["LSTM", "325.0 ± 34.4", "1.81e5 ± 3.33e4", "396.1 ± 23.7", "2.62e5 ± 2.90e4"],
            ["Transformer", "299.8 ± 26.1", "1.55e5 ± 2.33e4", "269.8 ± 2.51", "1.34e5 ± 2.01e3"],
            ["MSTFN", "271.1 ± 5.49", "1.28e5 ± 3.96e3", "263.7 ± 1.98", "1.29e5 ± 1.80e3"],
        ],
    )
    add_caption(
        doc,
        "表：五轮实验 MAE、MSE 的均值与标准差（↓ 越好）。MSE 量级约为日功率平方，故数值远大于 MAE。",
    )
    add_para(
        doc,
        "从均值看：短期 MAE/MSE 最优均为 MSTFN（MAE 271.1，MSE 约 1.28×10⁵），"
        "其次 Transformer（299.8 / 1.55×10⁵），LSTM 最弱（325.0 / 1.81×10⁵）。"
        "长期同样 MSTFN 最优（MAE 263.7，MSE 约 1.29×10⁵），Transformer 接近"
        "（269.8 / 1.34×10⁵），LSTM 明显落后（396.1 / 2.62×10⁵）。"
        "从稳定性（std）看：MSTFN 短期 MAE std 仅 5.49、长期 MAE std 仅 1.98，显著低于"
        "Transformer（26.1 / 2.51）与 LSTM（34.4 / 23.7）；MSE 的 std 也呈相同趋势。"
        "说明多模态融合不仅降低误差水平，也提升了五轮实验的可重复性。",
    )

    add_heading_cn(doc, "3.2 分种子明细（便于核对 mean/std）", 2)
    add_para(
        doc,
        "下表给出各种子测试 MAE，用于核对总体表中的均值与波动来源；MSE 可与各目录 "
        "summary.txt 对照。Transformer 短期 seed=123 偏高，是其短期 std 偏大的主因之一；"
        "MSTFN 各种子 MAE 集中在较窄区间，与较小的 std 一致。",
        first_line_indent=True,
    )
    add_table(
        doc,
        ["模型", "任务", "42", "123", "456", "789", "2024", "mean±std (MAE)"],
        [
            ["LSTM", "short", "288.5", "345.9", "365.9", "290.3", "334.6", "325.0±34.4"],
            ["LSTM", "long", "357.9", "420.5", "403.3", "407.1", "391.6", "396.1±23.7"],
            ["Transformer", "short", "272.1", "337.7", "289.8", "314.1", "285.1", "299.8±26.1"],
            ["Transformer", "long", "266.9", "269.5", "269.5", "273.8", "269.1", "269.8±2.51"],
            ["MSTFN", "short", "262.7", "276.5", "273.3", "274.3", "268.7", "271.1±5.49"],
            ["MSTFN", "long", "265.7", "263.6", "261.2", "265.7", "262.5", "263.7±1.98"],
        ],
    )

    add_heading_cn(doc, "3.3 可视化分析（seed=456，共 8 图）", 2)
    add_para(
        doc,
        "选取 seed=456：MSTFN 长期 MAE 最优，Transformer/LSTM 在该种子上亦具代表性。"
        "下列先给出三模型叠加对比总图，再给出分模型单图，便于观察季节形态与日波动差异。",
    )

    # --- short 4 figures ---
    add_heading_cn(doc, "3.3.1 短期预测（H=90）", 3)
    add_figure(
        doc,
        FIG_DIR / "short" / "short_compare.png",
        "图 3-1  短期三模型对比（seed=456）：蓝色为真实值，绿/橙/红分别为 LSTM、Transformer、MSTFN 预测。"
        "可见 MSTFN 与 Transformer 能跟上入秋抬升，但整体振幅仍小于真实日尖峰；LSTM 偏差更大。",
        width_in=6.0,
    )
    add_figure(
        doc,
        FIG_DIR / "short" / "LSTM.png",
        "图 3-2  短期 LSTM 单独结果（seed=456）。预测偏平滑且局部趋势跟踪弱，MAE 明显高于另外两模型。",
        width_in=5.8,
    )
    add_figure(
        doc,
        FIG_DIR / "short" / "Transformer.png",
        "图 3-3  短期 Transformer 单独结果（seed=456）。水平与大致走势优于 LSTM，但仍未复现尖锐峰谷，呈方差低估。",
        width_in=5.8,
    )
    add_figure(
        doc,
        FIG_DIR / "short" / "mstfn.png",
        "图 3-4  短期 MSTFN 单独结果（seed=456）。在三者中更贴近真实均值水平与抬升方向，曲线仍相对平滑。",
        width_in=5.8,
    )

    # --- long 4 figures ---
    add_heading_cn(doc, "3.3.2 长期预测（H=365）", 3)
    add_figure(
        doc,
        FIG_DIR / "long" / "long_compare.png",
        "图 3-5  长期三模型对比（seed=456）。Transformer 与 MSTFN 均抓住冬高夏低与秋季回升；"
        "LSTM 全年误差更大。夏季低谷附近存在缺失日（红×）。细线绘制以便区分三条预测。",
        width_in=6.1,
    )
    add_figure(
        doc,
        FIG_DIR / "long" / "LSTM.png",
        "图 3-6  长期 LSTM 单独结果（seed=456）。季节轮廓存在但幅度/相位偏差较大，夏秋季误差明显。",
        width_in=5.8,
    )
    add_figure(
        doc,
        FIG_DIR / "long" / "Transformer.png",
        "图 3-7  长期 Transformer 单独结果（seed=456）。季节主形清晰，长期 MAE≈270，日频抖动被平滑。",
        width_in=5.8,
    )
    add_figure(
        doc,
        FIG_DIR / "long" / "mstfn.png",
        "图 3-8  长期 MSTFN 单独结果（seed=456）。该种子长期 MAE=261.2，为三者最好；"
        "夏季低谷与秋冬抬升方向正确，适合作为主汇报曲线之一。",
        width_in=5.8,
    )

    add_heading_cn(doc, "3.4 结果归纳", 2)
    add_para(
        doc,
        "综合五轮 mean±std：（1）精度——MSTFN 在短期、长期的 MAE 与 MSE 均值上均为最优；"
        "Transformer 长期可与之接近，LSTM 长期差距最大。（2）稳定性——以 MAE/MSE 的标准差衡量，"
        "MSTFN 最稳，Transformer 长期亦稳但短期 std 偏大，LSTM 短期与长期 std 都较大。"
        "（3）可视化——确定性 MAE 训练下曲线普遍比真实更平滑，与“误差指标优、尖峰不完全复现”一致；"
        "读图时结合表中 MAE/MSE 更客观。",
    )

    # ===================== 4 =====================
    add_heading_cn(doc, "4. 讨论", 1)
    add_heading_cn(doc, "4.1 主要结论", 2)
    add_para(
        doc,
        "数据侧：分钟级分层填补 + 月天气站际级联（FONTENAY 主站，BAGNEUX/MEUDON/SURESNES 填补，"
        "NBJBROU 参考 92/94/75）保证了功率与天气序列的可用性。模型侧：MSTFN 综合最优；"
        "Transformer 长期强；LSTM 作基线。无泄漏 y_base 与短长差异化约束是长期稳定的关键。",
    )
    add_heading_cn(doc, "4.2 局限", 2)
    add_para(
        doc,
        "MAE 导致方差低估；月天气展开对日频帮助有限；并行解码偏平滑；缺失日不进损失但出现在图中，"
        "读图需区分无标签与预测失败。",
    )
    add_heading_cn(doc, "4.3 可改进方向", 2)
    add_para(
        doc,
        "短期加强电平/抬升校正；长期轻量近期均值与夏季类比降权；评价可加分位数或季节分段 MAE；"
        "并归档各版本 summary 以免实验结果被覆盖难追溯。",
    )
    add_heading_cn(doc, "4.4 总结", 2)
    add_para(
        doc,
        "本实验完成用电与天气数据构建、划分、三模型短长分训与五种子评测，并以 seed=456 给出 8 张"
        "对比可视化。建议以 MSTFN 为主结果，Transformer 为强对比，LSTM 为经典基线。",
    )

    # ===================== References =====================
    add_heading_cn(doc, "参考文献", 1)
    refs = [
        "[1] Dua D, Graff C. UCI Machine Learning Repository: Individual household electric power consumption Data Set[EB/OL]. Irvine, CA: University of California, School of Information and Computer Science, 2012.",
        "[2] Météo-France. Données climatologiques de base - mensuelles[EB/OL]. data.gouv.fr.",
        "[3] Ben Taieb S, Bontempi G, Atiya A F, Sorjamaa A. A review and comparison of strategies for multi-step ahead time series forecasting based on the NN5 forecasting competition[J]. Expert Systems with Applications, 2012, 39(8): 7067-7083.",
        "[4] Ben Taieb S, Sorjamaa A, Bontempi G. Multiple-output modeling for multi-step-ahead time series forecasting[J]. Neurocomputing, 2010, 73(10-12): 1950-1957.",
        "[5] Bontempi G, Ben Taieb S, Le Borgne Y A. Machine learning strategies for time series forecasting[M]//Business Intelligence: Second European Summer School, eBISS 2012. Berlin: Springer, 2013: 62-77.",
        "[6] Hochreiter S, Schmidhuber J. Long short-term memory[J]. Neural Computation, 1997, 9(8): 1735-1780.",
        "[7] Cho K, van Merriënboer B, Gulcehre C, et al. Learning phrase representations using RNN encoder-decoder for statistical machine translation[C]//Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing. Doha: Association for Computational Linguistics, 2014: 1724-1734.",
        "[8] Vaswani A, Shazeer N, Parmar N, et al. Attention is all you need[C]//Advances in Neural Information Processing Systems. 2017: 5998-6008.",
        "[9] Zhou H, Zhang S, Peng J, et al. Informer: Beyond efficient Transformer for long sequence time-series forecasting[C]//Proceedings of the AAAI Conference on Artificial Intelligence. 2021, 35(12): 11106-11115.",
        "[10] Wu H, Xu J, Wang J, Long M. Autoformer: Decomposition Transformers with auto-correlation for long-term series forecasting[C]//Advances in Neural Information Processing Systems. 2021, 34: 22419-22430.",
        "[11] Bai S, Kolter J Z, Koltun V. An empirical evaluation of generic convolutional and recurrent networks for sequence modeling[EB/OL]. arXiv:1803.01271, 2018.",
        "[12] Zhang Y, Ma L, Pal S, Zhang Y, Coates M. Multi-resolution time-series Transformer for long-term forecasting[EB/OL]. arXiv:2311.04147, 2023.",
    ]
    for ref in refs:
        p = doc.add_paragraph()
        pf = p.paragraph_format
        pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
        pf.space_after = Pt(3)
        pf.first_line_indent = Cm(-0.74)
        pf.left_indent = Cm(0.74)
        run = p.add_run(ref)
        set_run_font(run, size=10.5)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT_PATH)
    return OUT_PATH


if __name__ == "__main__":
    path = build_report()
    print(f"Wrote: {path}")
    for p in sorted((FIG_DIR / "short").glob("*.png")) + sorted((FIG_DIR / "long").glob("*.png")):
        print(" fig:", p.name, "ok" if p.exists() else "MISSING")
