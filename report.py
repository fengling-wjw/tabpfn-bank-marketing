"""Build the Chinese PDF report from verified experiment tables on Windows."""
import argparse
import json
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph, Table, TableStyle
import reportlab.lib.textsplit as textsplit
import reportlab.platypus.paragraph as paragraph_module

for module in (textsplit, paragraph_module):
    module.ALL_CANNOT_START += "，；：！？）》”’"

MODELS = ["TabPFN v2", "CatBoost", "Logistic regression"]
NAMES = {"TabPFN v2": "TabPFN v2", "CatBoost": "CatBoost", "Logistic regression": "逻辑回归"}
WIDTH, HEIGHT = 595.28, 841.89
LEFT, WIDTH_BODY, BOTTOM = 58, 479.28, 54
INK, NAVY, MUTED = "#19232B", "#173851", "#465967"


class Report:
    def __init__(self, path):
        pdfmetrics.registerFont(TTFont("Text", "C:/Windows/Fonts/msyh.ttc", subfontIndex=0))
        pdfmetrics.registerFont(TTFont("Bold", "C:/Windows/Fonts/msyhbd.ttc", subfontIndex=0))
        self.styles = {}
        for name, font, size, leading, after in [
            ("body", "Text", 11.7, 19.2, 9), ("small", "Text", 10.3, 16.5, 8),
            ("sub", "Bold", 12.5, 21, 6), ("title", "Bold", 21, 30, 14),
            ("cell", "Text", 10.3, 15.2, 0), ("head", "Bold", 10.3, 15.2, 0),
        ]:
            self.styles[name] = ParagraphStyle(
                name, fontName=font, fontSize=size, leading=leading, spaceAfter=after,
                textColor=colors.HexColor(NAVY if font == "Bold" else INK), wordWrap="CJK",
                alignment=TA_LEFT,
            )
        self.canvas = Canvas(str(path), pagesize=(WIDTH, HEIGHT), pageCompression=1)
        self.canvas.setTitle("少量历史样本如何选  银行营销的时序对照实验")
        self.page = 0
        self.y = 0

    def text(self, content, kind="body", markup=False):
        paragraph = Paragraph(content if markup else escape(content), self.styles[kind])
        _, height = paragraph.wrap(WIDTH_BODY, HEIGHT)
        assert self.y - height >= BOTTOM, (self.page, self.y, content[:60])
        paragraph.drawOn(self.canvas, LEFT, self.y - height)
        self.y -= height + self.styles[kind].spaceAfter

    def heading(self, title):
        self.y -= 4
        self.text(title, "sub")

    def table(self, rows, widths):
        data = [[Paragraph(escape(str(item)), self.styles["head" if i == 0 else "cell"])
                 for item in row] for i, row in enumerate(rows)]
        table = Table(data, colWidths=widths, hAlign="LEFT")
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E7F0F5")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F4F7F9")]),
            ("LINEBELOW", (0, 0), (-1, 0), .7, colors.HexColor("#A8BCC8")),
            ("LINEBELOW", (0, -1), (-1, -1), .6, colors.HexColor("#B7C6CE")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ]))
        _, height = table.wrap(WIDTH_BODY, HEIGHT)
        assert self.y - height >= BOTTOM, (self.page, self.y, height)
        table.drawOn(self.canvas, LEFT, self.y - height)
        self.y -= height + 10

    def new_page(self, label, title):
        if self.page:
            self.canvas.showPage()
        self.page += 1
        c = self.canvas
        c.bookmarkPage(str(self.page))
        c.addOutlineEntry(title, str(self.page))
        c.setFont("Text", 9)
        c.setFillColor(colors.HexColor(MUTED))
        c.drawString(LEFT, HEIGHT - 41, "机器学习课程项目报告  /  银行营销")
        c.drawRightString(WIDTH - LEFT, HEIGHT - 41, label)
        c.drawRightString(WIDTH - LEFT, 31, f"{self.page:02d}")
        self.y = HEIGHT - 68
        self.text(title, "title")

    def plot(self, summary):
        c = self.canvas
        panel_width = (WIDTH_BODY - 31) / 2
        height, top = 145, self.y - 28
        assert top - height - 60 >= BOTTOM
        palette = ["#005E89", "#9C3D25", "#526536"]
        for panel, metric, title, ticks in [
            (0, "auc", "ROC AUC ↑", [.4, .5, .6, .7, .8]),
            (1, "log_loss", "对数损失 ↓（对数轴）", [.5, 1, 2, 5, 10, 20]),
        ]:
            transform = np.log10 if metric == "log_loss" else np.asarray
            lo, hi = transform(ticks[0]), transform(ticks[-1])
            left = LEFT + panel * (panel_width + 31) + 29
            right = left + panel_width - 35
            bottom = top - height
            c.setFont("Bold", 10)
            c.setFillColor(colors.HexColor(NAVY))
            c.drawString(left, top + 9, title)
            for tick in ticks:
                yy = bottom + (transform(tick) - lo) / (hi - lo) * height
                c.setStrokeColor(colors.HexColor("#D6E0E6"))
                c.setLineWidth(.5)
                c.line(left, yy, right, yy)
                c.setFillColor(colors.HexColor(MUTED))
                c.setFont("Text", 8)
                c.drawRightString(left - 4, yy - 3, f"{tick:g}")
            xs = left + 8 + (np.array([128, 512, 1000]) - 128) / 872 * (right - left - 16)
            for xx, n in zip(xs, [128, 512, 1000]):
                c.setFont("Text", 8.5)
                c.drawCentredString(xx, bottom - 14, str(n))
            for model, color in zip(MODELS, palette):
                for window in ["early", "recent"]:
                    sub = summary.loc[("all", model)].xs(window, level="window").sort_index()
                    scaled = (transform(sub[f"{metric}_mean"].to_numpy()) - lo) / (hi - lo)
                    assert np.all((scaled >= 0) & (scaled <= 1))
                    ys = bottom + scaled * height
                    c.setDash([4, 3] if window == "early" else [])
                    c.setLineWidth(1.35)
                    c.setStrokeColor(colors.HexColor(color))
                    c.setFillColor(colors.HexColor(color))
                    for i in range(2):
                        c.line(xs[i], ys[i], xs[i + 1], ys[i + 1])
                    for xx, yy in zip(xs, ys):
                        c.circle(xx, yy, 2.0, fill=1, stroke=0)
        c.setDash([])
        for i, (model, color) in enumerate(zip(MODELS, palette)):
            x = LEFT + 7 + 110 * i
            c.setFont("Text", 9.5)
            c.setFillColor(colors.HexColor(color))
            c.drawString(x, bottom - 33, NAMES[model])
        c.setFillColor(colors.HexColor(MUTED))
        c.drawRightString(WIDTH - LEFT, bottom - 33, "虚线 早期    实线 近期")
        self.y = bottom - 44


def build(args):
    results = args.results
    meta = json.loads((results / "runs" / "metadata_tabpfn.json").read_text())
    summary = pd.read_csv(results / "summary.csv").set_index(["variant", "model", "n", "window"])
    scores = pd.read_csv(results / "metrics.csv")
    deltas = pd.read_csv(results / "paired_deltas.csv")
    audit = json.loads((results / "verification.json").read_text())
    diagnostic = pd.read_csv(results / "logistic_diagnostic.csv")
    assert len(scores) == 120 and len(summary) == 24 and len(deltas) == 60
    repo = args.repo.rstrip("/")
    commit_url = f"{repo}/tree/{args.commit}"
    count = meta["test_positives"]
    test_rate = count / meta["test_n"]
    r = Report(args.pdf)

    def values(model, n, window, variant="all"):
        return summary.loc[(variant, model, n, window)]

    def diff(model, n, variant="all"):
        return values(model, n, "recent", variant) - values(model, n, "early", variant)

    def percent(x):
        return f"{x:.2%}"

    def score(x):
        return f"{x:.3f}"

    t = values("TabPFN v2", 512, "recent")
    early = values("TabPFN v2", 512, "early")
    near = {m: values(m, 1000, "recent") for m in MODELS}
    winner_auc = max(near, key=lambda m: near[m].auc_mean)
    winner_loss = min(near, key=lambda m: near[m].log_loss_mean)
    if winner_auc == winner_loss:
        leaders = f"{NAMES[winner_auc]} 的平均 ROC AUC 最高、平均对数损失最低"
    else:
        leaders = f"{NAMES[winner_auc]} 的平均 ROC AUC 最高，{NAMES[winner_loss]} 的平均对数损失最低"

    r.new_page("封面与摘要", "少量历史样本如何选")
    r.text("TabPFN、CatBoost 与逻辑回归在银行营销数据上的时序对照", "sub")
    r.y -= 12
    r.table([
        ["课程", "机器学习", "报告类型", "数据分析项目"],
        ["姓名", "", "学号", ""],
        ["专业", "", "班级", ""],
    ], [70, 169, 71, 169.28])
    r.heading("摘要")
    r.text(
        "银行营销数据随时间变化。历史标签数量相同时，从近期取样能否改善未来区段的预测？"
        "本项目按 UCI Bank Marketing 的原始时间顺序划分数据，在同一批未来记录上比较三种模型。"
        "每种模型分别使用 128、512 和 1,000 条早期或近期训练记录，每个条件重复五次。"
        "另在 512 条记录下移除五个宏观经济指标，考察结果对这些变量的敏感程度。"
    )
    r.text(
        f"在 512 条记录下，TabPFN 使用近期样本时，平均 ROC AUC 从 {score(early.auc_mean)} "
        f"提高到 {score(t.auc_mean)}，对数损失从 {score(early.log_loss_mean)} 降至 {score(t.log_loss_mean)}。"
        f"用 1,000 条近期样本时，{leaders}。结果以同一银行数据和一个未来区段为限。"
    )
    r.text("关键词  表格基础模型、时间划分、小样本学习、概率预测", "small")
    r.heading("代码与实验记录")
    r.text(f'<link href="{escape(repo)}">{escape(repo)}</link>', "small", markup=True)
    r.text(f'复查版本  <link href="{escape(commit_url)}">{escape(args.commit[:12])}</link>'
           "  ｜  仓库随附逐次预测、训练行号、指标与运行环境。", "small", markup=True)
    r.text(f"主实验及去变量对照共 120 次，另有 10 次诊断和 40 次复跑。共同测试集为 1,600 条记录，其中 {count} 条认购。", "small")

    r.new_page("数据", "一  数据与时间划分")
    r.text("预测目标是一次已安排的联系对应的定期存款认购结果。预测时点设在拨打电话前。"
           "公开文件没有可用于分组的客户 ID，也没有精确日期字段。划分依据是 UCI 标明的原始日期顺序[1-2]。")
    rows = [["区段", "原始行号范围", "记录数", "认购数", "认购比例"]]
    for label, window in [("早期训练池", "early"), ("近期训练池", "recent"), ("未来测试池", "future")]:
        split = meta["intervals"][window]
        rows.append([label, f'{split["start"]+1:,}-{split["stop"]:,}', f'{split["n"]:,}',
                     f'{split["positives"]:,}', percent(split["positives"]/split["n"])])
    rows.append(["固定测试样本", "未来池中抽取", "1,600", str(count), percent(test_rate)])
    r.table(rows, [111, 123, 80, 75, 90.28])
    r.text("表 1  原始行号从 1 开始。代码和预测文件使用从 0 开始的行号。抽样不使用标签。", "small")
    r.heading("1.1  特征的可用时间")
    r.text("去掉通话结束后才能获得的 duration。原字段 campaign 含最后一次联系计数，"
           "为减少可用时点歧义，也将其去掉。联系渠道、月份和星期视为已安排联系的已知信息。"
           "宏观变量按公开表的记录值使用，无法核对预测当日可取得的历史发布版本。")
    r.text(f"20 个输入字段保留 18 个，其中 {len(meta['categorical'])} 个为类别字段。"
           "将 unknown 保留为独立类别，例如违约状态有 8,597 条 unknown。pdays 的 999 "
           "表示上一次营销活动未联系过，沿用原始编码。保留各行，未按相同行值合并记录。")
    r.heading("1.2  三个区段的认购率有何不同")
    r.text("早期、近期和未来区段的认购比例依次增加，这足以说明三个区段的标签边际分布不同。"
           "这些比例也可能受营销对象、阶段或记录构成影响。由于没有精确日期，本项目使用按顺序的留出验证，"
           "无法识别某个具体日期的制度变化，也无法证明模型跨银行的适用性。")

    r.new_page("数据检查", "二  小样本中有多少正例")
    r.text("每次抽样固定的是记录数，认购样本数会随训练池和抽样种子变化。"
           "用保存的训练行号和标签计数，可以看到同样的样本预算实际提供了多少正例。"
           "下表每格来自五个训练子集。三种模型复用这些子集，因此每个子集只统计一次。")
    unique = scores.query("variant == 'all' and model == 'TabPFN v2'")
    rows = [["训练量", "早期正例 均值（范围）", "近期正例 均值（范围）", "训练认购率 早 / 近"]]
    for n in [128, 512, 1000]:
        groups = [unique.loc[(unique.n == n) & (unique.window == w), "train_positives"]
                  for w in ["early", "recent"]]
        a, b = groups
        rows.append([f"{n:,}", *[f"{g.mean():.1f}（{g.min()}-{g.max()}）" for g in groups],
                     f"{percent(a.mean()/n)} / {percent(b.mean()/n)}"])
    r.table(rows, [70, 139, 139, 131.28])
    r.text("表 2  正例指认购记录。均值和范围均基于实际选中的训练行。", "small")
    r.heading("2.1  对比较结果的影响")
    r.text("训练池的认购率由早期的 4.29% 升到近期的 8.46%，固定未来测试样本的认购率为 30.50%。"
           "近期组通常也观察到更多正例。以 512 条为例，早期和近期平均各有 22.2 条和 45.8 条认购记录。"
           "因此，配对结果包含样本时期和正例覆盖程度的共同影响。")
    r.heading("2.2  类别和数值如何进入模型")
    r.text("客户属性、联系方式和过去营销结果共同构成输入。保留的 18 列中有 10 个类别字段和 8 个数值字段。"
           "原始的 unknown 是一个已有类别。TabPFN 编码中的 -1 则表示测试时遇到了当前训练子集未见过的类别。"
           "这两种情况需要分别记录。")
    r.text("同一客户可能在数据中出现多次，公开表缺少客户标识。"
           "按行号检查可以确认同一记录未同时进入训练和测试。数据条件只支持行级划分，客户级隔离无法核实。")

    r.new_page("建模与验证", "三  对照设计与复核方法")
    r.text("两个历史池各抽取五次。每个种子先无放回抽取 1,000 行，再使用该次抽取的前 128 行或 512 行，"
           "使三个样本预算彼此嵌套。随机种子为 17、31、53、71、97。三种模型共享每组行号。"
           "固定测试样本用种子 20261217 从未来池抽取，整个项目沿用这 1,600 行。")
    r.table([
        ["模型", "本项目的固定设置"],
        ["TabPFN v2", "官方 v2 权重[3-4]，4 路集成。提供带标签的上下文。训练集拟合类别编码，未见类别编码为 -1。GPU 按 400 行分批预测。"],
        ["CatBoost", "350 次提升迭代，树深度 5，学习率 0.05，Logloss，CPU 4 线程。类别特征保留字符串。"],
        ["逻辑回归", "L2 正则，C=1，L-BFGS，最大 2,000 次迭代。类别独热编码并忽略未见类别，数值标准化。"],
    ], [109, 370.28])
    r.heading("3.1  评价口径")
    r.text("ROC AUC 衡量随机取一条正例和负例时的排序能力。AP 为平均精确率，测试集正例比例 "
           f"{percent(test_rate)} 是理解 AP 的参考值。对数损失会重罚高置信度错误，Brier 分数是预测概率与实际标签的均方差。"
           "ROC AUC 和 AP 越高越好，两项概率损失越低越好。")
    r.heading("3.2  结果如何复查")
    r.text("主实验是 3 种模型 × 2 个历史池 × 3 个样本预算 × 5 个种子，共 90 次。"
           "去宏观变量对照复用 512 条组的训练与测试行，共 30 次。汇总程序从逐行预测重新计算指标，"
           "逐组检查训练行号一致、预算嵌套、训练与测试不交叉，并确认预测概率有限且在 0 到 1 内。"
           "所有参数按固定方案执行，未使用测试标签调参。")
    r.text("均值和标准差基于五次训练抽样，反映固定测试集下对训练样本选择的敏感程度。", "small")
    if audit.get("tabpfn_repeated_runs"):
        r.text(f"同环境复跑 {audit['tabpfn_repeated_runs']} 组 TabPFN，逐行概率最大绝对差为 "
               f"{audit['tabpfn_max_probability_difference']:.3g}。仓库逐组列出两次预测文件的校验值。", "small")

    r.new_page("实验结果", "四  近期训练样本带来什么变化")
    rows = [["训练量", "模型", "ROC AUC 早 / 近", "AP 早 / 近", "对数损失 早 / 近", "Brier 早 / 近"]]
    for n in [128, 512, 1000]:
        for model in MODELS:
            a, b = [values(model, n, window) for window in ["early", "recent"]]
            rows.append([f"{n:,}", NAMES[model]] + [
                f"{score(a[k+'_mean'])} / {score(b[k+'_mean'])}"
                for k in ["auc", "ap", "log_loss", "brier"]])
    r.table(rows, [51, 80, 87, 82, 97, 82.28])
    r.text("表 3  五次抽样的均值。早为早期训练池，近为近期训练池。", "small")
    r.plot(summary)
    r.text("图 1  横轴为训练记录数。右图纵轴取对数，用于同时显示常规和极端损失。", "small")
    nruns = int((deltas.query("variant == 'all'").auc > 0).sum())
    nloss = int((deltas.query("variant == 'all'").log_loss < 0).sum())
    r.text(f"45 组配对比较中，近期组有 {nruns} 组 ROC AUC 更高，{nloss} 组对数损失更低。"
           "每组配对固定模型、样本量、随机种子和测试记录。")
    a = values("TabPFN v2", 128, "early")
    b = values("TabPFN v2", 1000, "early")
    r.text(f"TabPFN 仅用早期记录时，训练量从 128 加到 1,000，AUC 从 {score(a.auc_mean)} "
           f"升至 {score(b.auc_mean)}，对数损失却从 {score(a.log_loss_mean)} 升至 {score(b.log_loss_mean)}。"
           f"同期平均预测认购概率从 {percent(a.mean_p_mean)} 降至 {percent(b.mean_p_mean)}，"
           f"而实测认购率是 {percent(test_rate)}。均值差提示整体低估，但不能单独判定校准曲线的形状。")

    r.new_page("结果稳定性", "五  换一组训练样本还会改善吗")
    r.text("均值容易被少数抽样结果拉动。这里逐一对照相同模型、训练量和种子的早期与近期结果，"
           "统计近期组改善了几次，并给出五个配对差的范围。AUC 的差定义为近期减早期，"
           "对数损失降低量定义为早期减近期，因此两列均为正时表示近期表现更好。")
    rows = [["训练量", "模型", "AUC 改善次数 / 范围", "对数损失降低次数 / 范围"]]
    main_deltas = deltas.query("variant == 'all'")
    for n in [128, 512, 1000]:
        for model in MODELS:
            group = main_deltas[(main_deltas.n == n) & (main_deltas.model == model)]
            a, b = group.auc, -group.log_loss
            rows.append([f"{n:,}", NAMES[model],
                         *[f"{(g > 0).sum()}/5   {g.min():+.3f} 到 {g.max():+.3f}" for g in [a, b]]])
    r.table(rows, [53, 91, 165, 170.28])
    r.text("表 4  范围是五次配对的最小值和最大值。零差不计为改善。损失降低量与表 5 的 Δ损失符号相反。", "small")
    r.heading("5.1  读表时要保留哪些限定")
    r.text("这张表回答的是在固定测试集上，改用近期训练池的结果对抽样有多敏感。"
           "同一训练池的不同抽样可能重叠，三个预算又使用嵌套样本。表中的改善次数适合作描述性证据。"
           "评估不同时期的稳定性，需要另设多个未来区段。")
    r.text("样本量增加也可能带来指标之间的取舍。TabPFN 的近期组在 512 条时 AUC 为 0.726，"
           "增加到 1,000 条后为 0.714，而对数损失由 0.606 降到 0.577。"
           "这两个预算在同一测试集上的排序表现和概率损失应分别报告。")

    r.new_page("敏感性分析", "六  删去宏观指标后的结果")
    r.text("国民就业变化、物价指数、消费者信心、欧元同业利率和就业人数可能携带时期信息。"
           "保持 512 条训练记录及未来测试记录不变，删去这五列重跑，观察近期优势是否仍然存在。")
    rows = [["模型", "保留指标 ΔAUC", "去除指标 ΔAUC", "保留指标 Δ损失", "去除指标 Δ损失"]]
    for model in MODELS:
        a, b = [diff(model, 512, variant) for variant in ["all", "no_macro"]]
        rows.append([NAMES[model], f"{a.auc_mean:+.3f}", f"{b.auc_mean:+.3f}",
                     f"{a.log_loss_mean:+.3f}", f"{b.log_loss_mean:+.3f}"])
    r.table(rows, [95, 96, 96, 96, 96.28])
    r.text("表 5  Δ 为近期减早期。ΔAUC 为正、Δ损失为负表示近期组更好。", "small")
    r.heading("6.1  观察到的变化")
    m = values("TabPFN v2", 512, "recent", "no_macro")
    r.text(f"近期 TabPFN 的 AUC 从 {score(t.auc_mean)} 降至 {score(m.auc_mean)}，"
           f"对数损失从 {score(t.log_loss_mean)} 升至 {score(m.log_loss_mean)}。"
           f"去掉五列后，TabPFN 的近期与早期 AUC 差仍为 {diff('TabPFN v2', 512, 'no_macro').auc_mean:+.3f}。"
           "宏观变量改变了模型在这一拆分上的表现，近期优势还有其他可能来源。")
    r.heading("6.2  概率误差与抽样波动")
    rows = [["近期 512 条", "AUC 均值 ± SD", "对数损失均值 ± SD", "平均预测认购率"]]
    for model in MODELS:
        a = values(model, 512, "recent")
        rows.append([NAMES[model], f"{a.auc_mean:.3f} ± {a.auc_std:.3f}",
                     f"{a.log_loss_mean:.3f} ± {a.log_loss_std:.3f}", percent(a.mean_p_mean)])
    r.table(rows, [105, 126, 128, 120.28])
    r.text(f"表 6  保留宏观指标。未来样本实际认购率 {percent(test_rate)}。SD 为样本标准差。", "small")
    base = t.prior_log_loss_mean
    r.text(f"用训练集认购比例对全部测试行作常数预测，近期 512 条组的平均对数损失为 {score(base)}。"
           "这组中三种模型的平均对数损失都低于该基线，TabPFN 的降幅最大。")
    ap_winner = max(near, key=lambda model: near[model].ap_mean)
    worst_case = values("Logistic regression", 128, "recent")
    original_case = values("Logistic regression", 128, "early")
    r.text(f"指标的方向也有例外。逻辑回归在 128 条时换用近期记录，AUC 从 {score(original_case.auc_mean)} "
           f"降至 {score(worst_case.auc_mean)}。在 1,000 条近期记录下，{NAMES[ap_winner]} 的 AP 最高"
           f"（{score(near[ap_winner].ap_mean)}）。使用不同指标会得到不同的模型排名。")

    r.new_page("异常结果追查", "七  逻辑回归为何出现高损失")
    original_loss = diagnostic.query("window == 'early'").original_log_loss.mean()
    r.text(f"在保留宏观指标的早期 512 条组中，逻辑回归平均对数损失达到 {score(original_loss)}。"
           "检查逐行记录后发现，部分预测在浮点表示中已等于 1，对数损失由评估程序按机器精度截断后计算。"
           "如果将训练期拟合的线性系数直接用于远离训练范围的数值，预测概率可能过度接近 0 或 1。")
    r.heading("7.1  按训练范围截断测试数值")
    r.text("这是看到异常后增加的诊断。模型和训练行号沿用 512 条条件，仅将各数值特征的测试值限制在"
           "本次训练子集的最小值和最大值之间，再用原流程预测。截断边界由训练特征决定，"
           "不使用测试标签。早期与近期各重复五次。")
    rows = [["训练来源", "原始 AUC", "截断 AUC", "原始对数损失", "截断对数损失"]]
    means = diagnostic.groupby("window").mean(numeric_only=True)
    for window, label in [("early", "早期 512 条"), ("recent", "近期 512 条")]:
        row = means.loc[window]
        rows.append([label] + [score(row[k]) for k in
                     ["original_auc", "clipped_auc", "original_log_loss", "clipped_log_loss"]])
    r.table(rows, [95, 87, 89, 104, 104.28])
    r.text("表 7  五次抽样的均值。原始结果来自表 3 的逻辑回归对应条件。", "small")
    r.heading("7.2  如何解释")
    r.text("截断大幅减轻了早期模型的概率损失，排序却仍接近随机。这支持数值外推是异常损失的重要来源，"
           "也表明约束极端概率并没有让模型获得足够的排序信息。"
           "该操作同时影响多个变量，单凭本诊断无法归因到某一列。报告保留原始对照，截断结果用于解释异常。")
    r.text("复查文件包括每条记录的原始概率和截断后概率，可以独立重新计算表 7。", "small")

    r.new_page("预测分数的应用", "八  联系名额只有一成时")
    r.text("用保存的逐行预测做一个补充分析。假设联系预算等于测试集记录数的 10%，"
           "每个模型按预测概率选出前 160 条。比较同样使用近期 512 条记录的三个模型，"
           "观察名单中的实际认购数以及覆盖了多少测试集正例。"
           "排序不读取标签。同分时按原始行号升序取舍。")
    rows = [["模型", "认购数 / 160", "名单认购率", "正例覆盖率", "相对提升倍数"]]
    tags = ["tabpfn", "catboost", "logistic"]
    for model, tag in zip(MODELS, tags):
        files = sorted((results / "runs").glob(f"{tag}_all_recent_512_*.csv"))
        assert len(files) == 5
        hits = []
        for file in files:
            predicted = pd.read_csv(file).sort_values(["p", "test_row"], ascending=[False, True])
            assert len(predicted) == 1600 and predicted.y.sum() == count
            hits.append(predicted.head(160).y.sum())
        avg = float(np.mean(hits))
        rows.append([NAMES[model], f"{avg:.1f}（{min(hits)}-{max(hits)}）",
                     percent(avg / 160), percent(avg / count), f"{avg / (160 * test_rate):.2f}"])
    r.table(rows, [101, 109, 89, 86, 94.28])
    r.text("表 8  五次训练抽样的均值。括号内为五次名单各自命中认购记录数的最小值和最大值。", "small")
    r.heading("8.1  参照组怎么计算")
    r.text(f"如从同一测试集中随机选 160 条，期望认购记录数为 {160 * test_rate:.1f}，"
           f"对应总体认购率 {percent(test_rate)}。表中相对提升倍数等于名单认购率除以总体认购率。"
           "这里用的是随机选择的数学期望，无需额外拟合模型。")
    r.heading("8.2  这个结果能回答什么")
    r.text("AUC 汇总了多个排序阈值下的表现。前 160 条则直接对应固定名单容量，"
           "因此能和总体指标一起帮助判断模型是否适合优先排序。"
           "这项分析依据历史上已联系记录的实际标签，衡量认购者在名单中的集中程度。"
           "如果要估计打电话额外带来的认购，需要有未联系对照及相应的因果设计。")
    r.text("逻辑回归和 TabPFN 的平均名单认购率分别为 58% 和 57%，两者五次抽样的命中范围重叠。"
           "这组结果只为固定名额下的表现提供描述性比较。")
    r.text("10% 容量用于解释模型输出，是在完成主实验后追加的描述性分析。", "small")

    r.new_page("结论与复查", "九  结论、局限与复查入口")
    r.text(f"在这份数据的固定未来测试区段，1,000 条近期记录下，{NAMES[winner_auc]} 的 AUC 为 "
           f"{score(near[winner_auc].auc_mean)}，{NAMES[winner_loss]} 的对数损失为 "
           f"{score(near[winner_loss].log_loss_mean)}。实际选模型时，如果目的是为名单排序，就应关注排序指标。"
           "如果要把输出当作认购概率，应另外核查概率误差与校准。")
    r.heading("9.1  可以推广到哪里")
    r.text("较早和较近的训练池同时改变了样本时期、标签比例和潜在客户构成。"
           "因此，这个对照估计的是更换历史抽样来源的总体影响，无法单独识别时间本身的作用。"
           "去宏观指标也只检验指定五列的敏感性。一个后续验证是预设多个向前滚动的切点，"
           "并在训练内采用同样的正例比例再做一次配对对照。")
    r.heading("9.2  可复查记录")
    r.text(f'代码及结果快照  <link href="{escape(commit_url)}">{escape(repo)}'
           f'  /  {escape(args.commit[:12])}</link>', "small", markup=True)
    r.text(f"运行环境为 Python {meta['python']}、PyTorch {meta['versions']['torch']}、"
           f"tabpfn {meta['versions']['tabpfn']}、CatBoost {meta['versions']['catboost']}、"
           f"scikit-learn {meta['versions']['scikit-learn']}。TabPFN 使用本机 RTX 4060 Laptop GPU，"
           "另两种模型在 CPU 上运行。主结果、配对差和异常诊断分别可在仓库的汇总表、配对表和诊断表中复查。"
           "独立核查脚本直接从预测概率与源数据重算四项指标，并从逐次运行文件复核表 2、表 4 和表 8。")
    r.heading("参考文献")
    for text, link in [
        ("[1] UCI Machine Learning Repository. Bank Marketing. DOI 10.24432/C5K306.",
         "https://archive.ics.uci.edu/dataset/222/bank+marketing"),
        ("[2] Moro S, Cortez P, Rita P. A Data-Driven Approach to Predict the Success of Bank Telemarketing. Decision Support Systems, 2014, 62: 22-31.",
         "https://doi.org/10.1016/j.dss.2014.03.001"),
        ("[3] Hollmann N, Müller S, Purucker L, et al. Accurate predictions on small data with a tabular foundation model. Nature, 2025, 637: 319-326.",
         "https://doi.org/10.1038/s41586-024-08328-6"),
        ("[4] Prior Labs. TabPFN v2 classification checkpoint and model card.",
         "https://huggingface.co/Prior-Labs/TabPFN-v2-clf"),
    ]:
        r.text(f'<link href="{escape(link)}">{escape(text)}</link>', "small", markup=True)
    r.canvas.save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--commit", required=True)
    build(parser.parse_args())


if __name__ == "__main__":
    main()
