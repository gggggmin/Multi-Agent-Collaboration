from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


OUT = Path(__file__).resolve().parents[1] / "硕士论文算法详解与样本量评估_审阅稿.docx"
d = Document()
sec = d.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(2.15)
sec.top_margin, sec.bottom_margin = Cm(1.85), Cm(1.75)
sec.footer_distance = Cm(0.9)


def font(style, size, cn="宋体", en="Calibri", bold=False):
    style.font.name = en
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.color.rgb = RGBColor.from_string("000000")
    style.element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), cn)


for name, size, cn, en, bold in [
    ("Normal", 11, "宋体", "Calibri", False),
    ("Title", 24, "微软雅黑", "Calibri", True),
    ("Subtitle", 12, "微软雅黑", "Calibri", False),
    ("Heading 1", 18, "微软雅黑", "Calibri", True),
    ("Heading 2", 12, "微软雅黑", "Calibri", True),
    ("Caption", 9.5, "宋体", "Calibri", False),
]:
    style = d.styles[name]
    font(style, size, cn, en, bold)
    fmt = style.paragraph_format
    fmt.line_spacing = 1.32 if name == "Normal" else 1.16
    fmt.space_before = Pt(9 if name == "Heading 2" else 0)
    fmt.space_after = Pt(6)
    ppr = style.element.get_or_add_pPr()
    for child in list(ppr):
        if child.tag == qn("w:pBdr"):
            ppr.remove(child)

footer = sec.footer.paragraphs[0]
footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
run = footer.add_run("论文算法审阅稿   ")
run.font.size = Pt(9)
run.font.color.rgb = RGBColor.from_string("666666")
field = OxmlElement("w:fldSimple")
field.set(qn("w:instr"), "PAGE")
footer._p.append(field)

d.core_properties.title = "Web 自动化测试的两个决策算法"
d.core_properties.subject = "硕士论文算法章节审阅稿与样本量评估"


def p(s, bold_lead=None):
    para = d.add_paragraph()
    if bold_lead:
        para.add_run(bold_lead).bold = True
        para.add_run(s)
    else:
        para.add_run(s)
    return para


def h(text):
    d.add_heading(text, 2)


def page(kicker, title):
    d.add_page_break()
    d.add_paragraph(kicker, "Subtitle")
    d.add_heading(title, 1)


def eq(text, label=""):
    para = d.add_paragraph()
    para.paragraph_format.left_indent = Cm(0.4)
    para.paragraph_format.space_after = Pt(5)
    para.paragraph_format.keep_together = True
    run = para.add_run(text + ("    " + label if label else ""))
    run.font.name = "Cambria Math"
    run.font.size = Pt(11.5)


def table(headers, rows, widths, center=()):
    t = d.add_table(rows=0, cols=len(headers))
    t.autofit = False
    for col, width in zip(t.columns, widths):
        col.width = Cm(width)
    ppr = t._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "5")
        el.set(qn("w:color"), "D9D9D9")
        borders.append(el)
    ppr.append(borders)
    padding = OxmlElement("w:tblCellMar")
    for side, twips in (("top", 85), ("bottom", 85), ("left", 125), ("right", 125)):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:w"), str(twips))
        el.set(qn("w:type"), "dxa")
        padding.append(el)
    ppr.append(padding)
    for i, values in enumerate((headers, *rows)):
        row = t.add_row()
        trp = row._tr.get_or_add_trPr()
        trp.append(OxmlElement("w:cantSplit"))
        if i == 0:
            trp.append(OxmlElement("w:tblHeader"))
        for j, (cell, value, width) in enumerate(zip(row.cells, values, widths)):
            cell.width = Cm(width)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            para = cell.paragraphs[0]
            para.paragraph_format.space_after = Pt(0)
            para.paragraph_format.line_spacing = 1.2
            para.paragraph_format.keep_with_next = False
            if j in center:
                para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = para.add_run(value)
            run.font.size = Pt(10.5)
            run.bold = i == 0
            run.font.color.rgb = RGBColor.from_string("FFFFFF" if i == 0 else "000000")
            if i == 0 or i % 2 == 0:
                shade = OxmlElement("w:shd")
                shade.set(qn("w:fill"), "26384A" if i == 0 else "F4F7FA")
                cell._tc.get_or_add_tcPr().append(shade)
    gap = d.add_paragraph()
    gap.paragraph_format.line_spacing = Pt(5)
    gap.paragraph_format.space_after = Pt(0)
    gap.add_run().font.size = Pt(5)


def ref(label, url):
    para = d.add_paragraph(label + " ")
    link = OxmlElement("w:hyperlink")
    rel = para.part.relate_to(url, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink", is_external=True)
    link.set(qn("r:id"), rel)
    run = OxmlElement("w:r")
    text = OxmlElement("w:t")
    text.text = url
    run.append(text)
    link.append(run)
    para._p.append(link)


d.add_paragraph("Web 自动化测试的两个决策算法", "Title")
d.add_paragraph("安全约束 PPO 与成本敏感 LinUCB", "Subtitle")
d.add_paragraph("硕士论文第三章与第四章审阅稿   2026 年 11 月 22 日", "Caption")
h("现有用例能支撑什么结论")
p("有足够材料撰写方法章节和阶段性实验。对真实场景中的算法优越性与跨系统泛化，现有证据还不够。最需要补的是独立需求任务、不同故障来源和独立的正确性判定。")
table(("已有证据", "计数单位", "能支撑的结论"), [
    ("Flask 回归套件", "80 条浏览器用例", "独立副本修正一条小计断言后 80/80 通过，说明原型可执行。原版为 79/80。"),
    ("PPO 受控基准", "3 个训练种子，共享 500 个模拟场景", "检验模拟环境中的动作和门槛。500 个场景是共享测试集，训练步数也不是独立实测任务。"),
    ("PPO 真实对照", "2 套系统 × 2 个模块，4 对任务", "阈值规则通过 1/4，安全 PPO 通过 0/4。两策略共 8 条运行轨迹，独立对照任务仍只有 4 个。"),
    ("LinUCB 浏览器实测", "4 组搜索场景 × 6 类故障，共 24 个注入样例", "验证同类脚本的单行修复及调用成本的权衡。10 种回放顺序仍复用这 24 项。"),
    ("Spree 店面检查", "4 项浏览器功能检查", "证明第二套系统可执行基本流程，为后续生成脚本和自愈实验提供环境。"),
], [3.6, 4.3, 8.8])
h("两个算法在同一条流程上的位置")
p("需求文档 → 检索需求 → Creator 生成 → Auditor 审计 → PPO 决定接受或修订 → 脚本生成 → 浏览器执行 → LinUCB 选择修复策略 → 复测。")
p("第三章研究生成阶段的多轮决策。第四章研究脚本失败后的策略选择。论文可将贡献写成状态与动作建模、质量约束、成本反馈和验证方法。PPO 与 LinUCB 的基础算法分别来自原始研究。")

page("第三章   生成阶段", "安全约束 PPO 控制多轮生成")
h("决策发生在每一次审计之后")
p("检索模块先给出该业务模块的原始需求。Creator 根据这些需求生成结构化用例，Auditor 返回通过标记以及错误、警告和无依据内容清单。控制器读取本轮审计结果与上一轮状态，决定接受当前用例集，或者指定下一轮修订重点。接受后才允许进入脚本生成。")
h("八维状态表示")
table(("状态量", "含义和来源"), [
    ("t", "当前轮次，最多 6 轮。"),
    ("E、W、H", "严重错误数、警告数、被审计标为幻觉的问题数。不同统计维度可能重叠。"),
    ("C、ΔC", "需求标题引用覆盖率与相邻轮的变化。第一轮的 ΔC 为 0。"),
    ("Q", "所有引用均能匹配原始需求的用例数占比。"),
    ("K", "累计成本特征。模拟中累加各动作成本，真实推理中使用已完成的修订轮数 t − 1。"),
], [3.8, 12.9])
eq("C = 匹配到的不同需求数 ÷ 当前模块的需求数")
eq("Q = 所有引用均可匹配的用例数 ÷ 当前用例数")
p("标题匹配统一字符宽度、大小写及编号附近的空格。合法引用可以是功能名，也可以是带正确编号的完整小节标题。输入向量将轮次、错误、警告、幻觉与累计成本分别除以 6、5、8、5、6 并截断至 1。覆盖增量截断在 [0, 1]。")
p("C 衡量需求是否被引用，Q 衡量引用是否可追溯。两者都基于文档标题匹配。用例步骤与预期结果的语义正确性仍由审计和独立复核判断。")
h("为什么用强化学习")
p("一轮决策会改变后续审计状态。继续修订可能补齐覆盖，也可能新增错误并增加交互次数。PPO 学习在多轮反馈下权衡结果质量和成本，其输出是下一步动作。")

page("第三章   生成阶段", "PPO 的训练目标与动作")
h("五种动作及其系统效果")
table(("动作", "真实流程中的效果", "模拟成本"), [
    ("接受", "结束生成迭代，将当前用例集交给后续环节。", "0"),
    ("补覆盖", "提示 Creator 优先补齐缺失的需求用例。", "0.70"),
    ("修一致性", "提示 Creator 优先修正错误及内容与需求不符的问题。", "0.80"),
    ("补边界", "提示 Creator 优先核对边界条件及相应断言。", "0.55"),
    ("刷新证据", "提示 Creator 重新核对已提供的需求并补正引用。当前实现复用原需求片段。", "0.95"),
], [3.05, 11.15, 2.5], center=(2,))
h("训练奖励")
p("定义 [z]₊ = max(z, 0)，带撇变量表示下一轮状态，c 表示本次模拟动作成本。模拟环境奖励可观测的质量改善，并扣除修订开销。")
eq("r修订 = 8[C′ − C]₊ + 2.5[E − E′]₊ + 2[H − H′]₊")
eq("          + 0.8[W − W′]₊ + 3[Q′ − Q]₊ − 1.5c")
eq("r合规接受 = 20 + 8C + 3Q − 1.5K")
eq("r违规接受 = −25 − 4E − 3H − 5[0.85 − C]₊")
p("达到最大轮次仍继续修订时，另扣 12 + 2E′ + H′。模拟状态按预设的随机转移规则变化，例如补覆盖会提高 C。真实模型可能引入新的审计问题，转移规律需要用实测轨迹检验。")
h("PPO 更新")
p("Actor 输出五个动作的概率，Critic 估计状态的长期价值。ρₜ 表示新旧策略对已执行动作的概率之比，Âₜ 表示相对当前价值预测的优势。策略使用裁剪目标抑制单次更新幅度 [1]。")
eq("L = 平均值{ min[ρₜÂₜ, clip(ρₜ, 1 − ε, 1 + ε)Âₜ] }")
p("受控实验使用两层各 64 单元的 MLP，学习率 0.0003，折扣因子 0.97。每个种子配置 50,000 个训练步。代码先训练标准 PPO，随后在受控评估与部署入口对动作做投影。")

page("第三章   生成阶段", "从模型动作到放行决定")
h("证据门槛与动作投影")
eq("G = (E = 0) ∧ (H = 0) ∧ (C ≥ 0.85) ∧ (Q ≥ 0.60)")
p("真实流程放行还要求 Auditor 的通过标记为真。控制器先从上述状态构造允许动作集合。证据不足时允许刷新证据或修一致性，有错误或幻觉时允许修一致性或刷新证据，仅覆盖不足时允许补覆盖或补边界。")
p("门槛满足时，可接受或补边界。PPO 提案不在允许动作集合内时，控制器依据当前状态选择规则推荐动作。如果提案为接受且 Auditor 未通过，实际动作改为修一致性。超过预定轮数仍未获准接受，记为达到轮次上限。")
h("手算示例")
p("搜索模块有 20 项需求，当前用例引用了其中 15 项。20 条用例中有 18 条引用全部有效，审计发现 1 个严重错误。此时 C = 0.75、Q = 0.90、E = 1。若 PPO 建议接受，投影后执行修一致性，因为严重错误优先阻塞放行。修正后重新计算指标，再决定是否补覆盖或接受。")
h("论文中的比较与解释")
table(("实验环境", "阈值规则", "安全 PPO"), [
    ("受控基准", "不安全接受率 0%，平均回报 28.244。", "不安全接受率 0%，平均回报 28.622。原始 PPO 的不安全接受率为 2.67%。"),
    ("真实模型 4 对任务", "通过 1/4，累计 266,613 Token。", "通过 0/4，累计 309,232 Token。"),
], [4.15, 5.6, 6.95])
p("两个门槛方案在受控基准中都拦住了违规接受。应通过共用门槛的阈值规则对照，检验 PPO 是否能提高真实通过率，或在相近质量下减少轮次与 Token。本轮真实小样本未显示这种优势。")
p("真实实验首轮的标题引用覆盖已达 100%，但多数用例集未获审计放行。这个现象说明，后续需要独立核对审计是否误报、修订是否改善真实断言，以及模拟转移与实测转移在哪些动作上不同。")

page("第四章   执行后自愈", "成本敏感 LinUCB 选择修复策略")
h("算法发生在脚本已经失败之后")
p("执行器把失败信息交给错误诊断模块。诊断器识别定位器、超时、断言、数据、语法或导入问题，并将诊断和脚本信息编码为上下文。LinUCB 对当前可用策略打分。执行器复测选中的修复候选，最后用复测结果和成本更新策略。")
h("上下文如何编码")
table(("特征组", "维数", "当前实现"), [
    ("错误类别", "6", "定位器、超时、断言、数据、语法、导入，按类别独热编码。"),
    ("定位类型", "5", "CSS、文本、角色、XPath、无定位类型。优先用诊断字段，缺失时从错误文本提取。"),
    ("数值特征", "5", "DOM 变化程度、尝试次数、脚本复杂度、历史成功率、预估成本。当前主流程填充尝试次数与脚本行数代理，其他数值项缺省为 0。"),
], [3.65, 1.45, 11.6], center=(1,))
p("默认向量共 16 维。尝试次数除以 3，脚本复杂度由行数除以 100 估计。数值特征截断至 [0, 1]。当前回放报告中的归一化成本由策略权重提供。")
h("线上可选策略")
table(("策略", "用途", "归一化成本"), [
    ("定位器规则", "对已知定位器异常尝试局部修复。", "0.12"),
    ("超时规则", "调整过短等待等时序问题。", "0.15"),
    ("LLM 修复", "由模型提出候选，需要复测。", "0.90"),
    ("停止并转人工", "当前实现返回无候选，结束自动尝试。", "0.05"),
], [3.8, 10.15, 2.75], center=(2,))
p("模拟策略池另外含断言规则与数据重置等动作。论文应注明模拟与当前线上可用动作的差异。单行真实 LLM 实验采用已知正确脚本检查编辑语义，再复测对应脚本。")

page("第四章   执行后自愈", "从一次失败到一次策略更新")
h("打分与动作选择")
p("设 x 为 16 维上下文。每个策略 a 独立维护矩阵 Aₐ 和向量 bₐ，初始化为单位矩阵和零向量。第一项预测当前策略的平均收益，第二项衡量新上下文中收益估计的不确定性 [2]。")
eq("θₐ = Aₐ⁻¹bₐ")
eq("UCBₐ(x) = θₐᵀx + α√(xᵀAₐ⁻¹x)，  α = 0.6")
p("选择得分最高的可用策略。分数相同时按策略列表顺序选取。每次失败最多尝试三次，已尝试的策略从候选集合移除。出现复测成功、选中停止策略或耗尽尝试后终止。")
h("复测如何产生奖励")
eq("r = S + V − 0.30c − 0.05 max(0, k − 1)")
p("S 按修复成功或失败取 1.00 或 −0.60。V 按复测通过或失败取 0.15 或 −0.50。c 为预设策略成本，k 为尝试序号。当前主流程将候选复测的同一结果用于 S 与 V，尚无独立全套回归指标。")
eq("Aₐ ← Aₐ + xxᵀ，  bₐ ← bₐ + rx")
p("只更新实际选择的策略，其他策略参数保持原值。主流程用当次验证结果更新。在有完整策略结果表的回放实验中，使用该策略的预先测得结果更新。")
h("定位器故障示例")
p("浏览器报告按钮定位不唯一，诊断为定位器故障。第一次选定位器规则，候选改用唯一的语义定位器。若复测通过，r = 1 + 0.15 − 0.30 × 0.12 = 1.114。该奖励提高相似上下文中定位器策略的预测收益。")
p("若规则本次失败，奖励为 −0.60 − 0.50 − 0.30 × 0.12 = −1.136。随后可能选择其他可用策略。如果同样一次尝试由 LLM 成功完成，奖励为 0.880。规则成本低的优势由奖励体现，LinUCB 仍需从反馈学习成功率。")
h("适用场景")
p("同一故障类别可能需要不同修法，反馈可迅速取得，且期望收益能由上下文特征近似。若固定规则已覆盖几乎所有可修复情况，冷启动探索会增加失败或调用。")

page("第四章   执行后自愈", "实验结果与两章的写法")
h("LinUCB 的真实修复对照")
table(("单次策略", "成功率", "LLM 调用率", "平均归一化成本"), [
    ("固定规则", "33.33%", "0%", "0.0783"),
    ("成本敏感 LinUCB", "91.67%", "85%", "0.7858"),
    ("每次都调用 LLM", "100%", "100%", "0.9000"),
], [6.0, 3.1, 3.4, 4.2], center=(1, 2, 3))
p("24 个来自 Flask 搜索的合成单行故障先逐条获得动作结果。DeepSeek 提出的 24 个单行修复通过了与参考脚本的语义检查及浏览器复测。各策略按同一批样例的 10 种顺序回放。LinUCB 的 91.67% 和 85% 来自回放，成本是设定权重。")
p("相比每例调用 LLM，LinUCB 在回放中减少 15 个百分点的 LLM 调用，修复成功率下降 8.33 个百分点。相比固定规则，它修复了更多故障，也调用了更多 LLM。早期关闭 LLM 的小样本对比中，LinUCB 为 23.33%，固定规则为 33.33%。两组策略池不同，分别解释。")
h("建议采用的章节结构")
table(("章节", "先写清楚的问题", "重点证据"), [
    ("第三章", "生成什么状态，何时接受，何时继续修订，为什么需要门槛。", "相同门槛下的 PPO 与阈值规则对照，模拟结果和真实结果各自列出。"),
    ("第四章", "脚本为什么失败，如何选策略，如何确认修复，如何计成本。", "同一故障上的固定规则、LinUCB 与全量 LLM 对照，列出有效修复及实际用量。"),
], [2.4, 6.7, 7.6])
h("可采用的贡献表述")
p("生成阶段提出面向需求可追溯性与审计信息的多轮决策建模，在标准 PPO 的基础上实施动作约束与接受门槛。阶段实验验证了受控环境中的约束行为，并揭示从模拟到真实交互的差距。")
p("自愈阶段构建面向故障上下文、复测反馈和调用成本的策略选择方法。在可控单行故障上测量不同策略的修复成功率与调用量，分析探索和成本权重带来的性能取舍。")

page("实验补强计划", "如何增加能支撑论文的样本")
h("先增加独立任务，再增加同一任务的运行次数")
p("生成部分建议先把任务扩充到约 24–40 个。可用两套系统，各取三到四个模块，每个模块选四到五组独立需求。每组用相同模型设置比较 PPO 与共用门槛的阈值规则，先用小批结果估计差异和离散程度，再决定是否每组重复三次。范围是执行起点，最终规模应根据目标效应和资源决定。")
p("自愈部分建议先构造约 48–72 个独立故障。六类故障各选 8–12 个，覆盖 Flask、Spree 和多种业务场景。增加不同根因、页面、用例来源和失败机制。同一原始脚本的多种变体按脚本分组，同一故障的多次回放用于估计运行顺序影响。")
h("先约定怎样判定有效")
p("生成部分的主要指标可定为独立审查通过率，另记有效需求覆盖、无依据断言率、运行时间与 Token。由两位标注者使用同一量表复核样例，有分歧再仲裁。真实模型审计结果可作为过程数据一起报告。")
p("自愈部分预先规定修复成功需同时满足业务断言保留、故障用例恢复、相关回归通过。另报 LLM 调用比例、实际 Token 与耗时。按同任务配对报告差值和区间，把同一系统、需求或脚本上的重复测量作为关联样本。按需求块和脚本家族分开训练与测试。")
h("最先补的三项实验")
p("① 用独立标注复核生成的错误与警告，修正审计误判，并对真实留出任务重做同门槛比较。")
p("② 在 Spree 上执行生成脚本并采集真实失败，扩展故障族，再开展相同故障上的策略对照。")
p("③ 保留本轮不占优的结果。用实测轨迹校准模拟转移或重新训练，固定配置后在留出集检验。")
h("算法来源与项目证据")
ref("[1] Schulman 等（2017）Proximal Policy Optimization Algorithms。", "https://arxiv.org/abs/1707.06347")
ref("[2] Li 等（2010）A Contextual-Bandit Approach to Personalized News Article Recommendation。", "https://arxiv.org/abs/1003.0146")
p("项目证据见 docs/research/实验结果记录.md 第 5–6 节。算法实现见 framework/rl 下的 generation_controller.py、safe_generation_env.py 和 contextual_healing_bandit.py。")

d.save(OUT)
print(OUT)
