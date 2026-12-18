from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_ROW_HEIGHT_RULE
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt


ROOT = Path(r"D:\测试智能体")
OUT = ROOT / "伍伦贡联合研究院研究生学位论文中期考核评价表_郭鸣敏_已填写.docx"
TITLE = "基于安全约束PPO与成本敏感LinUCB的多智能体Web自动化测试生成与脚本自愈方法研究"


def set_cell_border(cell):
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = tc_pr.first_child_found_in("w:tcBorders")
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tc_pr.append(borders)
    for side in ("top", "left", "bottom", "right"):
        tag = "w:" + side
        element = borders.find(qn(tag))
        if element is None:
            element = OxmlElement(tag)
            borders.append(element)
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), "6")
        element.set(qn("w:color"), "000000")


def set_run(run, size=11, bold=False):
    run.font.name = "宋体"
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "宋体")
    run.font.size = Pt(size)
    run.bold = bold


def add_paragraph(doc, text="", size=11, bold=False, align=None, after=0):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.line_spacing = 1.15
    if align is not None:
        p.alignment = align
    set_run(p.add_run(text), size, bold)
    return p


def add_cell_content(cell, label, content, size=9.5):
    cell.text = ""
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.05
    set_run(p.add_run(label), 10, True)
    if content:
        p = cell.add_paragraph()
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.10
        set_run(p.add_run(content), size)
    set_cell_border(cell)


doc = Document()
sec = doc.sections[0]
sec.page_width = Cm(21)
sec.page_height = Cm(29.7)
sec.top_margin = Cm(2.0)
sec.bottom_margin = Cm(1.7)
sec.left_margin = Cm(2.4)
sec.right_margin = Cm(2.4)

normal = doc.styles["Normal"]
normal.font.name = "宋体"
normal._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
normal.font.size = Pt(11)

add_paragraph(doc, "华中师范大学", 16, True, WD_ALIGN_PARAGRAPH.CENTER, 8)
for _ in range(4):
    add_paragraph(doc)
add_paragraph(doc, "伍伦贡联合研究院研究生学位论文", 16, True, WD_ALIGN_PARAGRAPH.CENTER, 5)
add_paragraph(doc, "中期考核评价表", 20, True, WD_ALIGN_PARAGRAPH.CENTER, 20)
for _ in range(2):
    add_paragraph(doc)

fields = [
    ("论文题目", TITLE),
    ("研究生姓名", "郭鸣敏"),
    ("学号", "2025124631"),
    ("导师姓名", "陈矛"),
    ("专业", "计算机科学"),
    ("研究方向", "检索增强"),
    ("入学时间", "2025年9月"),
    ("预计毕业时间", "2027年6月"),
]
for label, value in fields:
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(13 if label != "论文题目" else 8)
    p.paragraph_format.left_indent = Cm(1.0)
    p.paragraph_format.line_spacing = 1.2
    set_run(p.add_run(label + "："), 12, True)
    set_run(p.add_run(value), 12)

for _ in range(2):
    add_paragraph(doc)
add_paragraph(doc, "二〇二六年十一月", 12, False, WD_ALIGN_PARAGRAPH.CENTER)
doc.add_page_break()

table = doc.add_table(rows=9, cols=1)
table.autofit = False
table.columns[0].width = Cm(16.2)
table.style = "Table Grid"

entries = [
    ("学位论文题目：", TITLE, 0.8),
    ("是否按开题报告预定的内容及论文计划进度进行，如存在与开题报告内容不相符的部分，请说明原因：",
     "总体研究目标与开题报告一致，均围绕需求驱动的Web自动化测试生成与执行自愈。现将原方案中的强化学习迭代决策明确为安全约束PPO，将自愈策略选择明确为成本敏感LinUCB，属于研究方法的细化。原计划中的Spree跨系统完整实验和真实在线轨迹验证尚未完成，已列入下一阶段。", 2.8),
    ("已完成的研究内容及取得的成果：",
     "已完成检索增强需求处理、Creator–Auditor生成审计、质量闸门、Pytest/Playwright脚本生成、执行反馈与自愈原型。安全约束PPO在受控基准中经3个随机种子、各5万训练步及共享500个评估场景验证，不安全接受率为0%，平均回报28.766。成本敏感LinUCB在10个随机种子、各5000次模拟试验中，修复成功率76.23%，高于固定规则的70.94%。另有80条历史端到端测试通过记录和单例真实浏览器定位器故障修复案例。", 3.4),
    ("目前存在的或预期可能出现的问题，拟采用的解决方案：",
     "两项算法目前主要完成独立受控验证，尚未取代主流程中的旧决策器；真实多轮生成轨迹、批量浏览器故障注入及Spree跨系统证据不足。下一步将接入主流程并固定日志与数据划分，采集真实故障和决策轨迹，对照普通PPO、固定规则、普通LinUCB等基线，报告成功率、不安全接受率、运行成本和置信区间。", 2.8),
    ("下一步的工作计划和研究内容（如与开题报告内容不符，必须进行论证说明）：",
     "2026年11—12月：完成两项算法与主流程集成、数据记录及复现实验配置；2027年1—2月：开展真实浏览器多故障注入与生成轨迹试验；2027年3—4月：完成Spree跨系统对比、消融及统计分析；2027年5月：完成论文初稿和实验材料。相较开题报告，仅将较宽泛的强化学习与自愈方案聚焦为两项可检验方法，研究对象和总体目标不变。", 2.9),
    ("学生自评：",
     "本人已完成研究问题细化、原型实现和两项算法的受控实验，具备下一阶段实验基础。当前真实场景证据和主流程集成仍不足，拟按计划补齐，并在论文中如实区分受控结果与真实系统结果。\n研究生签名：                         年      月      日", 1.8),
    ("指导教师意见：",
     "我已审阅该生中期考核的全部内容，________该生通过中期考核。\n指导教师签名：                         年      月      日", 1.5),
    ("指导教师小组意见（如无，可不填）：",
     "指导教师小组负责人：                 年      月      日", 1.3),
    ("院（系）备案意见：",
     "院（系）公章：                       年      月      日", 1.2),
]

for row, (label, content, height) in zip(table.rows, entries):
    row.height = Cm(height)
    row.height_rule = WD_ROW_HEIGHT_RULE.AT_LEAST
    add_cell_content(row.cells[0], label, content, 9 if height >= 2.8 else 9.5)

doc.save(OUT)
print(OUT)
