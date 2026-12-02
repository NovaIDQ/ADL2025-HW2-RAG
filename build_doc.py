# -*- coding: utf-8 -*-
"""按 Workingnote.docx 的版式（样式/三线表/图题表题/参考文献）生成 RAG 实验报告"""
import os
import docx
from docx.shared import Pt, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

TPL = r"c:\Users\Lenovo\.trae-cn\attachments\aa9a27b5-1f70-4bb9-9294-cb8cd6515f72_4226a51e-542b-48bc-9a04-2ce9c07d7411_Workingnote.docx"
OUT = "RAG实验报告.docx"
FIG = "figs"

doc = docx.Document(TPL)
body = doc.element.body
for child in list(body):
    if child.tag.endswith("sectPr"):
        continue
    body.remove(child)


def para(text="", style=None, align=None, size=None, bold=False, indent=True,
         space_before=None, space_after=None, line=None):
    p = doc.add_paragraph(style=style)
    if text:
        r = p.add_run(text)
        r.bold = bold
        if size:
            r.font.size = Pt(size)
    if align is not None:
        p.alignment = align
    if space_before is not None:
        p.paragraph_format.space_before = Pt(space_before)
    if space_after is not None:
        p.paragraph_format.space_after = Pt(space_after)
    if line is not None:
        p.paragraph_format.line_spacing = line
    if not indent:
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.left_indent = Cm(0)
        p.paragraph_format.right_indent = Cm(0)
    return p


def _disable_numbering(p):
    """模板的标题与参考文献样式自带自动编号，这里统一关掉，编号改由正文手写。"""
    pPr = p._p.get_or_add_pPr()
    old = pPr.find(qn("w:numPr"))
    if old is not None:
        pPr.remove(old)
    numPr = OxmlElement("w:numPr")
    ilvl = OxmlElement("w:ilvl")
    ilvl.set(qn("w:val"), "0")
    numId = OxmlElement("w:numId")
    numId.set(qn("w:val"), "0")
    numPr.append(ilvl)
    numPr.append(numId)
    pPr.append(numPr)
    return p


def heading(text, level):
    p = doc.add_paragraph(text, style=f"Heading {level}")
    p.paragraph_format.keep_with_next = True
    return _disable_numbering(p)


def caption(text):
    p = doc.add_paragraph(text, style="Caption")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(4)
    return p


def figure(path, label, title, width_cm=14.2):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.add_run().add_picture(os.path.join(FIG, path), width=Cm(width_cm))
    caption(f"图 {label}  {title}")


def table(label, title, header, rows, widths, font_size=9, center_cols=None):
    cap = caption(f"表 {label}  {title}")
    cap.paragraph_format.keep_with_next = True
    t = doc.add_table(rows=1, cols=len(header))
    try:
        t.style = doc.styles["三线表"]
    except KeyError:
        t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.LEFT
    t.autofit = False
    for i, w in enumerate(widths):
        t.columns[i].width = Cm(w)

    def fill(cell, text, bold=False, align=WD_ALIGN_PARAGRAPH.LEFT):
        p = cell.paragraphs[0]
        p.style = doc.styles["表格内容"]
        p.alignment = align
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.left_indent = Cm(0)
        p.paragraph_format.right_indent = Cm(0)
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(1)
        for k, part in enumerate(str(text).split("\n")):
            if k:
                p.add_run().add_break()
            r = p.add_run(part)
            r.bold = bold
            r.font.size = Pt(font_size)
            r.font.name = "Times New Roman"

    hdr = t.rows[0]
    hdr._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
    th = OxmlElement("w:tblHeader")
    hdr._tr.get_or_add_trPr().append(th)
    for i, h in enumerate(header):
        fill(hdr.cells[i], h, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)
    for row in rows:
        tr = t.add_row()
        tr._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        for i, v in enumerate(row):
            al = WD_ALIGN_PARAGRAPH.CENTER if (center_cols and i in center_cols) \
                else WD_ALIGN_PARAGRAPH.LEFT
            fill(tr.cells[i], v, align=al)
    if len(rows) <= 7:
        for row in t.rows[:-1]:
            for cell in row.cells:
                for p in cell.paragraphs:
                    p.paragraph_format.keep_with_next = True
    doc.add_paragraph()  # 表后留一行空白，避免与下一段贴死


# ==================== 封面 ====================
para("《检索增强生成》", style="Normal", align=WD_ALIGN_PARAGRAPH.CENTER, size=16, indent=False,
     space_before=60)
para("Workingnote", style="Normal", align=WD_ALIGN_PARAGRAPH.CENTER, size=36, bold=True,
     indent=False, space_before=10, space_after=40)

cover = [
    ("姓    名", "＿＿＿＿＿＿＿＿＿＿"),
    ("学    号", "＿＿＿＿＿＿＿＿＿＿"),
    ("院    系", "计算机学院"),
    ("专    业", "＿＿＿＿＿＿＿＿＿＿"),
    ("指导老师", "＿＿＿＿＿＿＿＿＿＿"),
    ("交稿日期", "＿＿＿＿＿＿＿＿＿＿"),
]

# 题目单独成行，避免长标题折行后与字段块错位
p = doc.add_paragraph(style="Normal")
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(24)
p.paragraph_format.space_after = Pt(20)
r = p.add_run("题    目：检索增强生成流水线中的检索微调、提示词约束与动态上下文决策")
r.font.size = Pt(12)

cover_table = doc.add_table(rows=0, cols=2)
cover_table.alignment = WD_TABLE_ALIGNMENT.CENTER
cover_table.autofit = False
for label, value in cover:
    cells = cover_table.add_row().cells
    for cell, text, width, align in (
        (cells[0], label + "：", 3.8, WD_ALIGN_PARAGRAPH.RIGHT),
        (cells[1], value, 7.4, WD_ALIGN_PARAGRAPH.LEFT),
    ):
        cell.width = Cm(width)
        cp = cell.paragraphs[0]
        cp.alignment = align
        cp.paragraph_format.space_before = Pt(7)
        cp.paragraph_format.space_after = Pt(7)
        run = cp.add_run(text)
        run.font.size = Pt(12)

doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

# ==================== 标题与摘要 ====================
para("检索增强生成流水线中的检索微调、提示词约束与动态上下文决策",
     style="论文题目", align=WD_ALIGN_PARAGRAPH.CENTER, indent=False, space_after=12)
para("专业：＿＿＿＿＿＿　　学号：＿＿＿＿＿＿　　姓名：＿＿＿＿＿＿",
     style="Normal", align=WD_ALIGN_PARAGRAPH.CENTER, indent=False, size=12)
para("指导教师：＿＿＿＿＿＿　　依托课程：检索增强生成",
     style="Normal", align=WD_ALIGN_PARAGRAPH.CENTER, indent=False, size=12, space_after=12)

para("摘要：本文在检索增强生成的完整流水线上完成四组实验，依次考察检索器与重排器的微调、答案提示词的约束设计、推理阶段的消融分析，以及用强化学习决定送入生成端段落数的可行性。"
     "实验语料为 20 段短文，训练标注 9 条查询（其中 8 条带正样本），测试查询 4 条，其中 1 条在语料中没有答案。"
     "检索器以 intfloat/multilingual-e5-small 为基座，用批内负样本的对比学习损失训练 6 轮；重排器以 cross-encoder/ms-marco-MiniLM-L-12-v2 为基座，用二元交叉熵训练 20 轮；生成端固定为 Qwen3-1.7B，只推理、不更新参数。"
     "由于语料规模偏小，Recall@10 在各配置下均取 1.0，无法区分方案优劣，本文因此把 MRR@10 与答案级指标作为主要判据。"
     "结果显示，检索器微调使 MRR@10 由 0.9167 升至 0.9375，重排器微调后融合重排的 MRR@10 达到 1.0，而未微调的原版重排器把该指标压到 0.7656；"
     "提示词由一句话指令改为四条规则加两个示例后，答案平均相似度由 0.2385 升至 0.9605，原文合规率由 0.25 升至 1.0，拒答正确率由 0 升至 1.0。"
     "以近端策略优化训练的动态段落数策略在原版重排器环境下取得 0.9212 的平均奖励，高于最佳的固定配置 0.785，平均只送入 2.62 段而命中率保持 1.0。",
     style="摘要和关键词", indent=False, size=10.5, line=1.35)
para("关键词：检索增强生成；对比学习微调；交叉编码器重排；提示词约束；近端策略优化",
     style="摘要和关键词", indent=False, size=10.5, space_before=6, space_after=12)

# ==================== 1 引言 ====================
heading("1  引言", 1)
para("检索增强生成把参数化记忆与非参数化检索结合起来，让生成模型在作答时参考外部段落，以降低编造的概率。这条流水线可以拆成四段：查询编码与向量召回、候选重排、提示词构造、受限解码。四段之中任何一段失效，最终答案都会出错，而排错时又很难判断错误究竟来自检索还是生成。本文的实验就是在这样一条流水线上逐段替换组件、逐段度量效果，把每一处改动对应的指标变化记录下来。")
para("实验遵循课程给定的接口约束：推理脚本 inference_batch.py 在测试阶段不允许修改，可改动的只有 utils.py 中的提示词模板与答案解析函数；检索器与重排器允许微调，生成端 Qwen3-1.7B 只做推理。数据规模很小，语料 20 段、训练查询 9 条、测试查询 4 条。这一规模对指标解读的影响不是附注，而是决定结论边界的前提，第 5 章会单独说明在什么条件下哪些数字才有区分度。")
para("本文依次完成四项工作。检索侧，用 BM25 硬负样本与批内负样本构造训练对，分别以对比学习损失和二元交叉熵微调两个基座模型，训练损失按步记录，分别留下 12 个与 140 个采样点。提示词侧，从三个具体的失败输出出发，把“只能逐字抽取”“无答案必须输出 CANNOTANSWER”写成硬规则，再补两个示例，形成三版可切换的模板。分析侧，用重排器开关、进入生成端的段落数、错误案例三条线索拆解瓶颈，并说明 Recall@10 在本语料上为什么没有信息量。最后把“送入几段”看成一次单步决策，用近端策略优化训练一个只看重排分数分布的策略，与固定段落数的基线做对照。")

# ==================== 2 实验环境 ====================
heading("2  实验环境、数据与评价指标", 1)
heading("2.1  实验环境与可修改范围", 2)
para("实验在 Python 3.12 下完成，核心依赖为 transformers 4.56.1、torch 2.8.0、sentence-transformers 5.1.0 与 faiss-gpu-cu12 1.12.0，强化学习部分使用 stable-baselines3 2.9.2 与 gymnasium 1.4.0。训练与推理均在单卡环境运行，生成端以 bfloat16 加载，解码采用贪心策略，单条查询最多生成 64 个新词元。")
para("按作业要求，download.sh 只负责创建目录、下载数据集、索引与两个微调权重包，不执行任何包安装，也不下载原始大模型参数；索引由 save_embeddings.py 构建，落盘为 FAISS 向量文件、SQLite 原文库与编号映射三件套。inference_batch.py 保持原样，其 MD5 为 edf92842add8f6dd9b1b696b37f99558，提交前的自检脚本已逐项核对。")

heading("2.2  语料与标注构成", 2)
para("语料由 20 段独立短文构成，主题互不重叠，每段长度在一两句的量级。训练文件给出 9 条查询，其中 1 条没有正样本标注，构造训练对时被跳过，实际参与训练的是 8 条；每条查询附带一份 BM25 候选列表，硬负样本即从这份列表中抽取。测试文件 4 条，最后一条问的是超弦理论的验证实验，语料中并不存在对应段落，用来考察模型在无答案时是否按要求拒答。语料与标注的规模见表 2-1。")
table("2-1", "语料与标注规模",
      ["项目", "规模或说明"],
      [["语料段落", "20 段，主题互不重叠"],
       ["训练查询", "9 条，其中 8 条带正样本"],
       ["测试查询", "4 条，其中 1 条为无答案负例"],
       ["向量维度", "384（e5-small）"],
       ["索引类型", "FAISS IndexFlatIP，余弦相似度"],
       ["候选融合", "向量 top-30 与 BM25 top-20 加权融合为 top-40"],
       ["默认送入段落数", "8（消融实验取 1～10）"]],
      [4.0, 10.0], center_cols=[0])
para("语料规模带来的直接后果是候选池很小：10 个候选已经接近语料的一半，任何一路召回都能把正样本覆盖进来。这一点在第 3 章的指标表和第 5 章的消融中反复出现，也是本文把 MRR@10 作为主判据的原因。")

heading("2.3  推理流水线与评价指标", 2)
para("每个测试查询按五步处理。第一步用 e5-small 编码查询，向量做 L2 归一化后送入 FAISS，取相似度最高的 30 段。第二步把向量结果与训练文件给定的 BM25 候选用加权倒数排名融合，向量侧权重 1.0、词面侧权重 0.8，融合后保留 40 段。第三步用交叉编码器对 (查询, 段落) 逐一打分并按分数降序，截取前 K 段，默认 K 取 8。第四步把 K 段原文按编号拼接进提示词，交给 Qwen3 生成答案。第五步由 utils.py 的解析函数剥离思考块与前缀，并回查答案是否出自给定原文。")
para("评估使用三项指标。Recall@10 衡量正样本是否落在最终候选的前 10 位，MRR@10 衡量正样本排名倒数的均值，二者只反映检索与重排；答案相似度用字符级最长公共子序列计算预测与标准答案的重合比例，同时反映检索、提示词与生成三段。作业另要求统计答案句子相似度，本文在提示词对比中以此为主指标之一。")

# ==================== 3 微调 ====================
heading("3  检索器与重排器的微调", 1)
heading("3.1  训练数据构造", 2)
para("检索器的训练样本以查询为锚点。正样本取该查询标注的相关段落，原文前加 passage: 前缀，查询前加 query: 前缀，与 e5 的预训练格式保持一致。硬负样本从该查询的 BM25 候选中抽取，剔除正样本后最多取 4 段，这类段落与查询共享大量词面，却不是答案所在，梯度信号最强。若硬负样本不足 4 段，再从语料中随机采样补齐，并排除该查询的全部 BM25 候选，避免随机负样本与硬负样本重复。此外，同一批次内其他查询的正样本会自然成为负样本，负例数量由 4 段扩展到批次大小加 4。")
para("重排器的样本是句对级的二元标注。每个查询的全部正样本都保留，标记为 1；负样本由两部分组成，4 段来自 BM25 候选的硬负样本、2 段来自语料随机采样的易负样本，正负比为 1∶6。之所以让硬负样本占到四分之三，是因为本语料的干扰段落几乎都来自词面相近的候选，随机段落太容易被区分，对模型没有约束力。8 条查询最终得到 8 个正例与 48 个负例，共 56 个训练对。")

heading("3.2  损失函数", 2)
para("检索器采用 MultipleNegativesRankingLoss，即批内负样本的对比学习损失。对一个批次内的查询 qi 与其正样本 pi，损失写成 exp(s(qi,pi)/τ) 与批次内全部段落得分之和的比值取负对数，其中 s 为归一化向量的余弦相似度，分母遍历批次内所有段落。每个正样本被推向与其查询最近的位置，其余段落被同时推开。选择该损失有三个理由：一是不需要显式挖掘三元组，批内负样本天然提供大量负例；二是与本语料“一查询一正样本”的稀疏标注相匹配；三是训练目标与推理时的内积检索完全一致，不会出现训练与服务目标错配。")
para("重排器采用二元交叉熵，逐对独立计算。对 (查询, 段落) 打分得到的单个 logit 经 sigmoid 映射后与标签比较，损失为 −[y·log σ(s) + (1−y)·log(1−σ(s))]。重排只关心单段是否相关，是天然的二分类问题，不需要组内归一化的列表损失；推理时按 logit 降序排列，与训练目标一致。实现上直接使用训练器在单标签配置下的默认损失，避免手工传入尚未经过模型的特征张量——早期版本自行封装二分类损失时就踩过这个坑，损失能算出来，但训练完全不收敛。")

heading("3.3  超参数设置", 2)
para("两个模型的超参数见表 3-1。检索器训练 6 轮、批大小为 4，批大小受查询数量限制，再大就无法保证每批都有正样本；学习率 3e-5，前 10% 步数线性升温。重排器训练 20 轮、批大小 8，学习率 5e-5。重排器的轮数偏高并非主观设定，而是调参过程中逐步加到的结果：4 轮时 MRR@10 停在 0.7656，8 轮升到 0.7917，20 轮才达到 1.0，欠训练是早期重排失效的主要原因。")
table("3-1", "检索器与重排器的训练超参数",
      ["参数", "检索器", "重排器"],
      [["基座模型", "intfloat/multilingual-e5-small", "cross-encoder/ms-marco-MiniLM-L-12-v2"],
       ["损失函数", "MultipleNegativesRankingLoss", "二元交叉熵（BCEWithLogits）"],
       ["训练样本", "8 组（1 正 + 4 硬负）", "56 对（8 正 + 48 负）"],
       ["批大小", "4", "8"],
       ["训练轮次", "6", "20"],
       ["学习率", "3e-5", "5e-5"],
       ["线性升温比例", "0.1", "0.1"],
       ["负样本策略", "BM25 硬负 + 批内负", "4 硬负 + 2 易负"],
       ["损失采样点", "12", "140"]],
      [3.4, 6.0, 4.6], center_cols=[1, 2])

heading("3.4  训练过程与损失曲线", 2)
para("检索器的损失曲线见图 3-1，共 12 个采样点，每半个轮次记录一次。损失由首点的 0.6807 降至末点的 0.0967，最低点出现在 5.5 轮附近的 0.0227。曲线整体下行，但存在局部反弹，反弹集中在每轮重新打乱样本之后，硬负样本组合发生变化所致，并非过拟合：第 4 轮之后损失已在十分之一量级，查询与段落的内积判别基本饱和，继续训练的空间有限。")
figure("fig_bienc_loss.png", "3-1", "检索器训练损失曲线（6 轮，12 个采样点）")
para("重排器的损失曲线见图 3-2，横轴按训练步折算为轮次，共 140 个采样点。前 4 轮波动明显，单步损失最高到 4.17，来源是难分正负样本的 logit 震荡；第 8 轮起稳定收敛到百分之一以下，最后 10 步均值约 0.0127。损失迅速贴零与最终 MRR@10 达到 1.0 相互印证：模型把正样本的 logit 推到 2 到 5 之间，负样本压到负值，重排结果对这批数据已经饱和。")
figure("fig_ce_loss.png", "3-2", "重排器训练损失曲线（20 轮，140 个采样点，含 7 点滑动平均）")

heading("3.5  检索侧指标对比", 2)
para("在 8 条带标注的训练查询上做离线评估，结果见表 3-2。Recall@10 在五种配置下全部为 1.0，说明前 10 个候选总能覆盖正样本，这个指标在本语料上不具区分度。MRR@10 则把差异暴露出来：原版 e5 向量召回为 0.9167，落后于 BM25 的 0.9375；微调之后追平 BM25，唯一排名靠后的查询被拉到第 1。")
para("重排器的情况更值得注意。原版 ms-marco 重排把 MRR@10 从 0.9375 压到 0.7656，8 条查询中有 3 条的正样本被排到第 2 位甚至第 8 位。这个模型在英文检索数据上训练，对中文短段落的相关性判断与词面重叠高度耦合，更偏好“看起来像答案”的句子。微调 20 轮之后，融合召回加微调重排的 MRR@10 达到 1.0，8 条查询的正样本全部排在第 1。")
table("3-2", "检索侧指标对比（8 条训练查询）",
      ["配置", "Recall@10", "MRR@10"],
      [["BM25 排序，不重排", "1.0000", "0.9375"],
       ["e5-small 原版向量召回", "1.0000", "0.9167"],
       ["微调 e5-small 向量召回", "1.0000", "0.9375"],
       ["原版向量召回 + 原版重排器", "1.0000", "0.7656"],
       ["微调向量召回 + 微调重排器", "1.0000", "1.0000"]],
      [8.4, 3.2, 3.2], center_cols=[1, 2])

# ==================== 4 Prompt ====================
heading("4  提示词优化", 1)
heading("4.1  三版提示词的设计思路", 2)
para("第一版只有一句话指令，要求“根据下面的参考段落回答用户问题”。实测暴露出三种失败：答案写成完整句，与标准答案字面不符，相似度只有 0.36；模型自由改写，火星颜色一题被扩写成氧化铁的因果解释；无答案时输出自然语言说明，解析函数识别不出拒答，拒答正确率为 0。这三种失败分别属于格式、自由度和输出契约三个层面。")
para("第二版把要求写成四条编号规则：只能从参考段落提取原文片段，禁止改写、总结与编造；没有可直接回答的句子时必须且只能输出 CANNOTANSWER；答案优先控制在 5 到 30 字；不要输出解释、前缀与引号。规则解决的是自由度与契约两个层面，实测拒答正确率升到 1.0，相似度升至 0.7455，但火星一题仍被压缩成“火星因氧化铁呈红”，改写了原文。")
para("第三版在规则之后补了两个示例，一个正确抽取“巴黎”，一个在无关段落面前输出 CANNOTANSWER。示例的作用是把“只输出关键片段”这条抽象规则变成可模仿的具体行为，而不是再增加一条规则。三版以环境变量切换，推理脚本不做任何改动。另外，Qwen3 默认开启思考模式，会先输出大段思考内容而耗尽 64 个词元的预算，导致答案被截断；处理办法是在提示词末尾追加 /no_think，并在解析函数中兜底剥离未闭合的思考块。")

heading("4.2  版本间指标对比", 2)
para("三版提示词在同一批测试查询上的指标见表 4-1 与图 4-1。答案相似度由 0.2385 升至 0.7455 再升至 0.9605，原文合规率由 0.25 升至 0.75 再升至 1.0，拒答正确率在第二版即达到 1.0，命中率在第三版达到 1.0。第二版与第三版的差距集中在改写类错误上，说明规则能约束“不要做什么”，示例才能约束“具体怎么做”。")
table("4-1", "三版提示词的推理指标（4 条测试查询）",
      ["版本", "答案相似度", "命中率", "原文合规率", "拒答正确率"],
      [["v1 基础指令", "0.2385", "0.7500", "0.2500", "0.0000"],
       ["v2 规则约束", "0.7455", "0.7500", "0.7500", "1.0000"],
       ["v3 规则 + 示例", "0.9605", "1.0000", "1.0000", "1.0000"]],
      [4.0, 2.9, 2.6, 2.9, 2.9], center_cols=[1, 2, 3, 4])
figure("fig_prompt.png", "4-1", "三版提示词的四项指标对比")

heading("4.3  逐条输出与失败模式", 2)
para("逐条输出见表 4-2。第一个查询三版都能答对，差别在输出形态：第一版给出完整句，第二版起只给词语。第二个查询第三版输出“携带着生物体的遗传信息”，比第二版少了句末标点，相似度反而略高，原因是标准答案本身不带标点。第三个查询是分歧最大的一条，第一版与第二版都改写了原文，第三版才输出“红色”。第四个查询在第二版之后稳定输出 CANNOTANSWER。")
table("4-2", "三版提示词的逐条输出对比（括号内为句子相似度）",
      ["版本", "法国首都", "DNA 携带什么", "火星颜色", "超弦理论"],
      [["v1 基础指令", "法国的首都是巴黎。（0.36）", "DNA 是脱氧核糖核酸，携带着生物体的遗传信息。（0.52）",
        "火星的颜色主要是由于其表面含有氧化铁……（0.07）", "根据提供的参考段落，没有直接涉及……（0.00）"],
       ["v2 规则约束", "巴黎（1.00）", "携带着生物体的遗传信息。（0.80）", "火星因氧化铁呈红。（0.18）",
        "CANNOTANSWER（1.00）"],
       ["v3 规则+示例", "巴黎（1.00）", "携带着生物体的遗传信息（0.84）", "红色（1.00）",
        "CANNOTANSWER（1.00）"]],
      [2.4, 3.2, 3.4, 3.2, 3.2], font_size=7)
para("把失败输出归类，可以得到三类模式。格式漂移出现在第一版，两例，语义正确但字面不符，靠长度约束与示例修复；自由改写三版都有不同程度的残留，第一版三例、第二版一例、第三版零例，靠逐字抽取规则与解析层回查原文共同压制；拒答不规范只在第一版出现，靠“必须且只能”的强约束与解析函数的容错匹配修复。三类错误里，前两类影响答案质量，第三类直接让评估失效，因此修复顺序应当是先修契约、再修自由度。")

# ==================== 5 拓展分析 ====================
heading("5  拓展分析", 1)
heading("5.1  重排器开关的影响", 2)
para("把重排器去掉、保留与微调三种状态分别测一次，结果见表 5-1 与图 5-1。向量召回不重排的 MRR@10 为 0.9167，接上原版重排器后降到 0.7656，改用微调后的重排器则升到 1.0。同一条流水线，重排器从一个负收益组件变成最后一公里的关键组件，差别只在是否在目标语料上校准。")
table("5-1", "重排器开关对检索指标的影响",
      ["配置", "Recall@10", "MRR@10"],
      [["向量召回，不重排", "1.0000", "0.9167"],
       ["向量召回 + 原版重排器", "1.0000", "0.7656"],
       ["微调向量召回 + 微调重排器", "1.0000", "1.0000"]],
      [8.4, 3.2, 3.2], center_cols=[1, 2])
figure("fig_rerank.png", "5-1", "重排器开关与微调状态对 MRR@10 的影响")
para("这组结果说明，“要不要加重排”不是架构层面的问题，“重排器是否在目标域上校准”才是。原版 ms-marco 的重排分数反映的是英文检索数据里的相关性偏好，迁移到中文短段落时，它把与查询词面重合度高、句式像答案的段落排在前面，而真正含答案的段落反而后移。微调做的事就是把这套偏好重新对齐到本语料的相关性边界上。")

heading("5.2  送入段落数的消融", 2)
para("改变送入生成端的段落数 K，观察召回如何变化，结果见表 5-2 与图 5-2。微调重排器在 K 取 1 时 Recall@10 已经是 1.0，正样本稳定排在第 1；原版重排器需要 K 到 8 才补齐召回，K 取 1 时只有 0.625，8 条查询里漏掉 3 条；BM25 排序居中，K 取 1 时为 0.875，K 取 3 时补齐。")
table("5-2", "不同排序器下送入段落数 K 的召回变化",
      ["K", "微调重排 Recall", "微调重排 MRR", "原版重排 Recall", "原版重排 MRR", "BM25 Recall"],
      [["1", "1.000", "1.000", "0.625", "0.625", "0.875"],
       ["3", "1.000", "1.000", "0.875", "0.750", "1.000"],
       ["5", "1.000", "1.000", "0.875", "0.750", "1.000"],
       ["8", "1.000", "1.000", "1.000", "0.766", "1.000"],
       ["10", "1.000", "1.000", "1.000", "0.766", "1.000"]],
      [1.4, 2.9, 2.7, 2.9, 2.7, 2.7], center_cols=[0, 1, 2, 3, 4, 5])
figure("fig_topk.png", "5-2", "三种排序器下送入段落数 K 与 Recall@10 的关系")
para("K 的取值并不存在“越大越好”的单调关系。召回补齐之后，继续增加段落只会拉长提示词、引入干扰，MRR@10 也不再变化；原版重排器在 K 达到 8 之后指标停在 0.766，说明它只是把对的段落排进前 8，而不是排到第 1。对本语料而言，微调重排器把可用 K 压到 1，这既是最省的配置，也是第 6 章动态策略在饱和环境下全部选择 1 的原因。")

heading("5.3  指标可分辨性与实验局限", 2)
para("本实验的语料只有 20 段，10 个候选覆盖了近一半语料，Recall@10 因此恒为 1.0。任何基于 Recall@10 的结论都没有意义，这一点在表 3-2 与表 5-2 中可以直接看到。真正有区分度的是 MRR@10，取值跨度从 0.7656 到 1.0；答案级指标跨度更大，从 0.2385 到 0.9605。拒答正确率在第二版之后固定为 1.0，但测试集只有 1 条无答案查询，这个 1.0 的统计意义有限。")
para("样本量带来的另一个后果是方差大：单条查询的排名变化就会让 MRR@10 变动 0.0625，单条答案的改写就会让平均相似度变动 0.25。本文报告的每个数字都来自实际运行结果，但结论应理解为该规模下的方向性证据，而不是统计显著的效果量。若要得到更稳的结论，需要扩充语料与标注，并把 Recall 的截断位置从 10 下移到 1 或 3。")

# ==================== 6 RL ====================
heading("6  基于强化学习的动态段落数决策", 1)
heading("6.1  问题建模与环境设计", 2)
para("固定段落数是人为设定的成本与质量折中：K 小了会漏掉答案，K 大了会引入噪声、拉长提示词。把“送入几段”看成一个单步决策，输入是当前查询的重排分数分布，输出是段落数 M，就可以用强化学习来学这个折中。环境基于 gymnasium 实现，每条训练查询构成一个回合，回合只有一步，决策后立即结束。")
para("状态取 15 维，全部在推理阶段可观测且不依赖标签：前 10 维是交叉编码器对重排后前 10 段的分数，降序排列，不足则补末位分数；第 11 维是向量召回 top-1 的余弦相似度；第 12 维是 top-1 与 top-10 的分数间隔，用来表达置信度；第 13 维是融合候选总数除以 40；第 14 维是 BM25 首位在向量结果中的倒数排名，不在向量结果中则记 0；第 15 维为上一回合的 M 除以 10，单步设定下恒为 0，为后续扩展多步决策预留。动作空间为 10 个离散值，对应 M 取 1 到 10。")
para("奖励为命中项减长度成本，命中正样本记 1、未命中记 0，再按 M 的线性比例扣除 0.3 倍成本，即 r = hit(M) − 0.3·M/10。系数 0.3 的含义是每多看一段，代价相当于 3 个百分点的命中收益，多看 5 段必须换来至少 15 个百分点的命中提升才划算。")

heading("6.2  训练设置", 2)
para("策略使用近端策略优化训练，网络为两层 64 单元的全连接层，总步数 8000；每次采样 64 步，按 32 步切成 2 个小批，重复训练 10 轮，学习率 3e-4，随机种子固定为 42。折扣因子取 0，原因是回合只有一步，不存在未来收益的折现，此时优势估计退化为即时奖励，训练更稳定。详细配置见表 6-1。")
table("6-1", "动态段落数策略的训练配置",
      ["项目", "取值"],
      [["算法", "PPO（stable-baselines3）"],
       ["策略网络", "MlpPolicy，2 × 64，tanh"],
       ["总训练步数", "8000"],
       ["采样步数 / 批大小", "64 / 32"],
       ["内部迭代 / 学习率", "10 / 3e-4"],
       ["折扣因子", "0"],
       ["奖励成本系数", "0.3"],
       ["随机种子", "42"]],
      [5.0, 8.0], center_cols=[1])

heading("6.3  与固定段落数基线的对比", 2)
para("对比分两种环境。第一种环境的排序器使用原版 ms-marco，正样本位置有分布，决策空间不退化，结果见表 6-2 与图 6-1；第二种环境换成微调后的重排器，正样本稳定排在第 1，结果见表 6-3。两种环境共用同一套状态与奖励定义。")
table("6-2", "原版重排器环境下策略与固定基线对比（8 条训练查询）",
      ["策略", "平均奖励", "命中率", "平均段落数 M"],
      [["固定 M = 3", "0.7850", "0.8750", "3.00"],
       ["固定 M = 5", "0.7250", "0.8750", "5.00"],
       ["固定 M = 8", "0.7600", "1.0000", "8.00"],
       ["PPO 动态 M", "0.9212", "1.0000", "2.62"]],
      [4.4, 3.2, 3.2, 3.6], center_cols=[1, 2, 3])
figure("fig_rl.png", "6-1", "原版重排器环境下各策略的平均奖励与平均段落数")
para("固定基线的两难在同一张表里很明显。M 取 3 时平均只送 3 段，但命中率只有 0.875，8 条里漏 1 条；M 取 8 时命中率补齐，平均奖励却被长度成本拉到 0.76。PPO 的策略取得 0.9212，平均只送入 2.62 段，比 M 取 3 更省，命中率却与 M 取 8 持平。这说明策略确实在读分数分布，当前几段已经把答案覆盖时给出小 M，分数间隔不足以判断时给出大 M，而不是恒定输出某个值。")
table("6-3", "微调重排器环境下策略与固定基线对比",
      ["策略", "平均奖励", "命中率", "平均段落数 M"],
      [["固定 M = 3", "0.9100", "1.0000", "3.00"],
       ["固定 M = 5", "0.8500", "1.0000", "5.00"],
       ["固定 M = 8", "0.7600", "1.0000", "8.00"],
       ["PPO 动态 M", "0.9700", "1.0000", "1.00"]],
      [4.4, 3.2, 3.2, 3.6], center_cols=[1, 2, 3])
para("第二种环境下所有查询都选 M 取 1。这不是训练失败：微调后的重排器已把正样本稳定排在第 1，奖励函数下 M 取 1 就是严格最优解，平均奖励 0.97 也高于任何固定配置。策略的退化行为恰好是对“排序质量已经饱和”的正确响应，也说明动态段落数的收益来自排序不确定性，当重排器校准良好时，最少上下文就是最优策略。")

heading("6.4  推理脚本与端到端验证", 2)
para("配套脚本有两个。train_rl_topm.py 负责环境实现、策略训练以及与固定基线的对比评估，支持通过参数切换环境使用的重排器，也支持只评估不训练；rl_inference.py 加载训练好的策略，对每个查询输出 M，再复用推理脚本中的检索、重排与生成函数走完整流程。为防止误改，两个脚本都以只读方式调用 inference_batch.py 中已有的函数，未改动该文件本身。")
para("端到端验证在测试集 4 条查询上完成，策略全部选择 M 取 1，生成结果依次为“巴黎”“携带着生物体的遗传信息”“红色”与 CANNOTANSWER，与固定 K 取 8 的推理结果一致。这说明把段落数从 8 压到 1 并没有损失答案质量，在微调重排器已经饱和的前提下，它节省的是提示词长度与解码开销。")

# ==================== 7 结论 ====================
heading("7  结论与展望", 1)
heading("7.1  结论", 2)
para("本文围绕检索增强生成的四个环节完成了可复现的实验。检索侧，用 BM25 硬负样本与批内负样本微调 e5-small，使 MRR@10 由 0.9167 升至 0.9375；用 4 段硬负与 2 段易负微调 ms-marco 重排器，使融合重排的 MRR@10 达到 1.0，而未经微调的原版重排器会把该指标压到 0.7656。两个模型的训练损失曲线分别留下 12 个与 140 个采样点，收敛过程与指标变化相互对应。")
para("提示词侧，三版模板的对比给出了一个可操作的次序：先写死输出契约，保证无答案时能被解析为拒答；再收紧自由度，用逐字抽取规则压制改写；最后用示例把规则落成具体行为。答案相似度由 0.2385 升至 0.9605，原文合规率与拒答正确率都达到 1.0。")
para("分析侧，重排器开关与段落数消融共同指向一个结论：本流水线的瓶颈不在召回覆盖，而在排序是否把正确段落排到第 1。语料只有 20 段，Recall@10 恒为 1.0，这一指标在此规模下无法区分方案，MRR@10 与答案级指标才有分辨力。基于这一判断，第 6 章把段落数选择建成单步决策，用近端策略优化训练的策略在原版重排器环境下取得 0.9212 的平均奖励，高于最佳固定配置的 0.785，平均送入 2.62 段而命中率保持 1.0。")

heading("7.2  不足与后续工作", 2)
para("实验的主要不足来自数据规模。20 段语料、8 条带正样本的训练查询、4 条测试查询，使所有指标的方差都偏大，单条样本的错误就能让均值变动一个可观的比例，结论只能作为方向性证据。后续若要提高说服力，需要把语料扩充到百段以上的量级，把 Recall 的截断位置下移到 1 与 3，并增加无答案查询的数量，让拒答指标具备统计意义。")
para("第二个方向是把动态决策从单步扩展为多步。当前设定下回合只有一步，策略学到的是一次性判断；若把“是否继续追加段落”建模为序列决策，奖励可以加入边际收益，让策略在生成过程中根据已读内容决定是否索取更多候选。第三个方向是把策略的输入从重排分数扩展到生成端的置信度，例如用答案与原文的重合比例作为状态的一部分，使决策同时考虑检索质量与生成质量。")

# ==================== 参考文献 ====================
doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
heading("参考文献", 1)
refs = [
    "Wang L, Yang N, Huang X, et al. Multilingual E5 Text Embeddings: A Technical Report[J]. arXiv preprint arXiv:2402.05672, 2024.",
    "Reimers N, Gurevych I. Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks[C]//Proceedings of EMNLP-IJCNLP. 2019: 3982-3992.",
    "Henderson M, Al-Rfou R, Strope B, et al. Efficient Natural Language Response Suggestion for Smart Reply[J]. arXiv preprint arXiv:1705.00652, 2017.",
    "Nogueira R, Cho K. Passage Re-ranking with BERT[J]. arXiv preprint arXiv:1901.04085, 2019.",
    "Qwen Team. Qwen3 Technical Report[R]. 2025.",
    "Schulman J, Wolski F, Dhariwal P, et al. Proximal Policy Optimization Algorithms[J]. arXiv preprint arXiv:1707.06347, 2017.",
    "Raffin A, Hill A, Gleave A, et al. Stable-Baselines3: Reliable Reinforcement Learning Implementations[J]. Journal of Machine Learning Research, 2021, 22(268): 1-8.",
    "Johnson J, Douze M, Jégou H. Billion-scale Similarity Search with GPUs[J]. IEEE Transactions on Big Data, 2019, 7(3): 535-547.",
    "Gao Y, Xiong Y, Gao X, et al. Retrieval-Augmented Generation for Large Language Models: A Survey[J]. arXiv preprint arXiv:2312.10997, 2023.",
]
for i, r in enumerate(refs, 1):
    p = doc.add_paragraph(style="参考文献")
    p.paragraph_format.first_line_indent = Cm(-0.74)
    p.paragraph_format.left_indent = Cm(0.74)
    p.paragraph_format.space_after = Pt(2)
    _disable_numbering(p)
    p.add_run(f"[{i}] {r}")

doc.save(OUT)
print("saved", OUT)
