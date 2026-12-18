"""根据 中期答辩ppt大纲.md 生成中期答辩 PPT（23 页）。

第 13 页按 docs/research/实验结果记录.md 第 11 节更新了 PPO 四轮上限复验与 Optuna 的真实结果。
"""
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

OUT = Path(__file__).resolve().parents[2] / "docs" / "presentations" / "汇报成品" / "中期答辩_20261127.pptx"
FONT = "Microsoft YaHei"
NAVY, BLUE, GRAY, LIGHT, RED, GREEN = (
    RGBColor(0x1F, 0x2A, 0x44), RGBColor(0x2F, 0x6D, 0xB5), RGBColor(0x55, 0x5B, 0x66),
    RGBColor(0xEE, 0xF3, 0xFA), RGBColor(0xC0, 0x39, 0x2B), RGBColor(0x2E, 0x8B, 0x57),
)

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
count = [0]


def text(slide, x, y, w, h, content, size=16, bold=False, color=NAVY, align=None, fill=None, anchor=None):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if fill is not None:
        box.fill.solid()
        box.fill.fore_color.rgb = fill
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor or MSO_ANCHOR.TOP
    lines = content if isinstance(content, list) else [content]
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(6)
        if align:
            p.alignment = align
        r = p.add_run()
        r.text = line
        r.font.size, r.font.bold, r.font.name = Pt(size), bold, FONT
        r.font.color.rgb = color
    return box


def new_slide(title, section=""):
    s = prs.slides.add_slide(BLANK)
    count[0] += 1
    bar = s.shapes.add_shape(1, 0, 0, prs.slide_width, Inches(0.95))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()
    text(s, 0.5, 0.15, 11.3, 0.7, title, 26, True, RGBColor(255, 255, 255))
    if section:
        text(s, 10.3, 0.28, 2.7, 0.5, section, 13, False, RGBColor(0xBF, 0xD4, 0xF0), PP_ALIGN.RIGHT)
    text(s, 12.3, 7.05, 0.9, 0.35, str(count[0]), 12, False, GRAY, PP_ALIGN.RIGHT)
    return s


def bullets(slide, items, x=0.6, y=1.25, w=12.1, h=5.6, size=18):
    return text(slide, x, y, w, h, ["• " + t for t in items], size)


def note(slide, content, y=6.3, color=BLUE, size=15):
    text(slide, 0.6, y, 12.1, 0.8, content, size, True, color, fill=LIGHT, anchor=MSO_ANCHOR.MIDDLE)


def table(slide, rows, x=0.6, y=1.3, w=12.1, col_w=None, size=14, row_h=0.5):
    n, m = len(rows), len(rows[0])
    shape = slide.shapes.add_table(n, m, Inches(x), Inches(y), Inches(w), Inches(row_h * n))
    t = shape.table
    if col_w:
        for i, cw in enumerate(col_w):
            t.columns[i].width = Inches(cw)
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            c = t.cell(i, j)
            c.text = ""
            p = c.text_frame.paragraphs[0]
            r = p.add_run()
            r.text = str(val)
            r.font.size, r.font.name = Pt(size), FONT
            r.font.bold = i == 0
            r.font.color.rgb = RGBColor(255, 255, 255) if i == 0 else NAVY
            c.fill.solid()
            c.fill.fore_color.rgb = BLUE if i == 0 else (LIGHT if i % 2 else RGBColor(255, 255, 255))
    return t


def code(slide, lines, x=0.6, y=1.3, w=7.4, h=4.6, size=15):
    text(slide, x, y, w, h, lines, size, False, NAVY, fill=RGBColor(0xF5, 0xF5, 0xF5))


# ---------------- 1 ----------------
s = prs.slides.add_slide(BLANK)
count[0] += 1
bg = s.shapes.add_shape(1, 0, 0, prs.slide_width, prs.slide_height)
bg.fill.solid()
bg.fill.fore_color.rgb = NAVY
bg.line.fill.background()
text(s, 0.9, 2.0, 11.5, 1.8, "基于安全约束PPO与成本敏感LinUCB的\n多智能体Web测试生成与自愈研究", 38, True, RGBColor(255, 255, 255))
text(s, 0.9, 4.3, 11.5, 0.6, "硕士学位论文 · 中期答辩", 22, False, RGBColor(0xBF, 0xD4, 0xF0))
text(s, 0.9, 5.2, 11.5, 0.6, "汇报人：__________    指导教师：__________    2026 年 11 月", 16, False, RGBColor(0xBF, 0xD4, 0xF0))

# ---------------- 2 ----------------
s = new_slide("项目流程与两个决策点", "项目与算法入门")
steps = ["需求检索", "用例生成", "用例审计", "脚本执行", "修复与复测"]
for i, name in enumerate(steps):
    text(s, 0.6 + i * 2.5, 1.6, 2.0, 0.8, name, 18, True, RGBColor(255, 255, 255), PP_ALIGN.CENTER, BLUE, MSO_ANCHOR.MIDDLE)
    if i < 4:
        text(s, 2.55 + i * 2.5, 1.7, 0.5, 0.6, "→", 24, True, GRAY, PP_ALIGN.CENTER)
text(s, 3.0, 2.7, 4.5, 1.6,
     ["决策点一（创新一）", "用例审计未通过时：选修订方向，并判断何时放行", "→ 安全约束 PPO"],
     16, False, NAVY, fill=LIGHT)
text(s, 7.8, 2.7, 4.9, 1.6,
     ["决策点二（创新二）", "脚本执行失败时：可信验收修复，并决定有限模型调用先给谁", "→ 可信验收 + 迁移调度"],
     16, False, NAVY, fill=LIGHT)
note(s, "研究主线：用例审计失败后，先修什么、什么时候放行？脚本运行失败后，用什么方法修、有限调用先给谁？", y=4.9)

# ---------------- 3 ----------------
s = new_slide("近端策略优化（PPO）是什么", "项目与算法入门")
bullets(s, [
    "Proximal Policy Optimization：从多轮交互中学习选择动作的强化学习算法",
    "训练时用裁剪目标抑制过大的策略变动，更新稳定",
    "项目用途：在用例审计未通过时，提出下一轮用例的修订方向",
    "参考：Schulman 等，PPO 原论文，arXiv:1707.06347",
])

# ---------------- 4 ----------------
s = new_slide("线性置信上界（LinUCB）是什么", "项目与算法入门")
bullets(s, [
    "Linear Upper Confidence Bound：按当前特征给每个选项打分",
    "分数 = 预期收益 + 探索项；选出后根据反馈更新参数",
    "项目用途一：为单个失败脚本选择修复策略",
    "项目用途二：为一批待修故障排序，决定有限模型调用先给谁",
    "参考：Li 等，LinUCB，WWW 2010",
])

# ---------------- 5 ----------------
s = new_slide("研究问题：多个审计缺陷同时出现，先修哪个？", "创新一：带质量约束的多轮用例修订")
bullets(s, [
    "以购物车用例为例：优惠规则写错、边界情况遗漏、需求引用不足",
    "三类问题对应不同修订动作，每修一轮都要重新生成和审计",
], h=2.0)
note(s, "研究问题：从同一个未达标起点出发，在相同预算内，PPO 能否比固定规则更容易达标？奖励权重的选择会怎样影响它？", y=3.6, size=18)

# ---------------- 6 ----------------
s = new_slide("现有方法与本研究的区别", "创新一：带质量约束的多轮用例修订")
table(s, [
    ["现有方法", "怎样做", "与本研究的区别"],
    ["提示驱动的测试生成", "把页面信息和任务提示交给模型，生成表单测试", "关注生成后的决策：审计失败后下一轮先修什么（ACM TOSEM）"],
    ["生成、验证、修复循环", "ChatUniTest 检查生成的单元测试能否通过验证再修复", "在脚本生成前审查业务用例，依据需求覆盖、引用证据和审计缺陷决定修订和放行"],
    ["固定缺陷优先规则", "有严重错误或幻觉先修一致性，再证据，再覆盖", "直接实验基线；PPO 与规则共用放行条件"],
], col_w=[2.6, 4.4, 5.1], size=14, row_h=1.0)
text(s, 0.6, 5.6, 12.1, 0.9, "说明：执行时筛选动作已有 Shielding 研究（AAAI 2018）；本项目的设计在于怎样把 Web 用例的审计状态转化成允许动作和放行条件。", 14, False, GRAY)

# ---------------- 7 ----------------
s = new_slide("问题建模：状态、动作与状态转移", "创新一：带质量约束的多轮用例修订")
table(s, [
    ["要素", "内容"],
    ["状态", "轮次、严重错误数、警告数、幻觉数、需求覆盖率、覆盖率变化、证据一致性、累计成本"],
    ["动作", "接受 / 补覆盖 / 修一致性 / 补边界 / 重核证据"],
    ["状态转移", "Creator 按选定方向修订，Auditor 重新审计，产生下一轮状态"],
    ["目标", "有限轮次内改善质量并控制修订成本，满足共同闸门时放行"],
], col_w=[2.2, 9.9], size=16, row_h=0.8)

# ---------------- 8 ----------------
s = new_slide("项目设计一：参数化的修订奖励", "创新一：带质量约束的多轮用例修订")
text(s, 0.6, 1.3, 12.1, 0.9, "r = w_C·ΔC + w_E·ΔE + w_H·ΔH + w_W·ΔW + w_Q·ΔQ − λ_c·c", 22, True, BLUE, PP_ALIGN.CENTER, LIGHT, MSO_ANCHOR.MIDDLE)
bullets(s, [
    "人工初值依次为 8、2.5、2、0.8、3、1.5：奖励覆盖率提升、严重错误减少、幻觉减少、警告减少、证据一致性提升，扣除模拟修订成本",
    "完整奖励函数已集中配置 16 个系数，涵盖一步修订、达标接受、不安全接受、超限失败四类；原人工值仍为默认配置",
    "算例：只消除一项严重错误、动作成本 0.80 → 2.5 − 1.5×0.80 = 1.30",
    "实现：framework/rl/safe_generation_env.py（RewardWeights）",
], y=2.5, size=17)

# ---------------- 9 ----------------
s = new_slide("原算法：PPO 怎样学习修订策略？", "创新一：带质量约束的多轮用例修订")
bullets(s, [
    "三步：在模拟环境采样轨迹 → 估计动作优势 → 用裁剪目标更新策略",
    "ρ_t：新旧策略对同一动作的概率比；Â_t：相对价值基线的优势估计",
], h=1.8)
text(s, 0.6, 2.9, 12.1, 0.9, "L_clip = E_t [ min( ρ_t·Â_t , clip(ρ_t, 1−ε, 1+ε)·Â_t ) ]", 22, True, BLUE, PP_ALIGN.CENTER, LIGHT, MSO_ANCHOR.MIDDLE)
note(s, "PPO 负责学习策略参数；Optuna 负责选择训练该策略时使用的奖励权重。", y=4.4, size=18)

# ---------------- 10 ----------------
s = new_slide("项目设计二：动作投影与质量放行", "创新一：带质量约束的多轮用例修订")
code(s, [
    "生成初始用例",
    "每轮审计并计算质量状态",
    "  若通过共同闸门 → 放行",
    "  若达到轮次上限 → 记录失败并停止",
    "  PPO 提议一个动作",
    "  若动作越界 → 用对应规则动作替换",
    "  若仍提议接受且审计未通过 → 改为修一致性",
    "  执行修订，进入下一轮审计",
], w=6.6, h=4.6, size=16)
text(s, 7.5, 1.3, 5.2, 4.6, [
    "共同闸门：",
    "• 严重错误 = 0、幻觉 = 0",
    "• 覆盖率 ≥ 85%",
    "• 证据一致性 ≥ 60%",
    "• Auditor 通过；最多六轮",
    "",
    "示例：覆盖率 90%、证据一致性 45% 时，PPO 提议接受，动作投影改为重核证据。",
], 16, False, NAVY, fill=LIGHT)
note(s, "动作投影决定这一步允许做什么，质量闸门决定用例能不能放行。", y=6.2)

# ---------------- 11 ----------------
s = new_slide("超参数优化：Optuna 在外层选权重，PPO 在内层训练", "创新一：带质量约束的多轮用例修订")
text(s, 0.6, 1.2, 12.1, 0.7, "提出一组权重 → 用这组奖励重训 PPO → 固定验证场景评估 → 结果交回 Optuna → 提出下一组权重", 16, True, BLUE, PP_ALIGN.CENTER, LIGHT, MSO_ANCHOR.MIDDLE)
table(s, [
    ["环节", "实际实现"],
    ["搜索空间", "core：8 个核心系数；full：全部 16 个；其余用默认值。人工配置作为对照 trial 先入队"],
    ["候选采样", "单目标默认使用多变量 TPE"],
    ["提前裁剪", "MedianPruner：每个训练种子后报告当前平均效用，裁剪表现落后的试验"],
    ["默认配置", "40 个 trial、每组 2 个训练种子、每个种子 15,000 步；SQLite 记录可续跑"],
], y=2.1, col_w=[2.2, 9.9], size=15, row_h=0.8)
text(s, 0.6, 6.4, 12.1, 0.6, "一个 trial 选定一组奖励超参数，PPO 在这个 trial 内学习策略参数。工具：experiments/tune_reward_weights.py", 14, False, GRAY)

# ---------------- 12 ----------------
s = new_slide("超参数优化：用什么标准选权重？", "创新一：带质量约束的多轮用例修订")
text(s, 0.6, 1.2, 12.1, 0.9, "U = p_安全接受 − 2·p_不安全接受 − 0.05·C̄_修订", 22, True, BLUE, PP_ALIGN.CENTER, LIGHT, MSO_ANCHOR.MIDDLE)
bullets(s, [
    "单目标：用统一任务效用评价各组策略，不用被调的奖励自评，避免循环评价",
    "两种接受率取 0–1，成本为平均模拟修订成本；两个系数在一次搜索中固定",
    "多目标：NSGA-II 求非支配解（接受率↑、不安全接受率↓、成本↓），用 Pareto 前沿展示取舍",
    "默认 safe_ppo 带动作投影，违规接受被拦截，差异主要体现在达标率与成本；可另评估 raw_ppo 观察未投影时的违规频率",
], y=2.4, size=17)

# ---------------- 13 (updated with new results) ----------------
s = new_slide("验证设计：已有证据与尚缺证据", "创新一：带质量约束的多轮用例修订")
table(s, [
    ["阶段", "内容与结果"],
    ["已做：四轮上限模拟复验", "相对严重缺陷优先规则：历史 5 万步 PPO +2.37 个百分点 [+1.22, +3.56]；新种子 5 万步 +1.52 [+0.07, +2.85]。相对审计阈值规则无稳定增益（−0.37 [−1.52, +0.61]）"],
    ["已做：不占优的条件（如实报告）", "多类严重缺陷并存：PPO 71.93% 低于缺陷优先规则 83.00%；8,192 步短训练 PPO 低于规则（−2.63 / −4.74）"],
    ["已做：Optuna 初步结果", "16 个试次，验证效用 0.760→0.775，但新种子留出达标率 72.93%→70.81%，未泛化；需与最终训练步数对齐后重做"],
    ["已做：真实单步对照", "搜索严重错误数 规则 1 / PPO 8；购物车 规则 3 / PPO 5；4 个分支均未达标（样本很小）"],
    ["待做：真实同起点三方复验", "未参与调参的真实用例上比较缺陷优先规则、人工权重 PPO、调优权重 PPO；报告达标率、严重错误数、轮次与 Token"],
], col_w=[3.2, 8.9], size=13, row_h=0.9)
note(s, "当前可写结论：同一门槛、最多四轮的受控模拟中，PPO 对缺陷优先规则有小幅提升；优势依赖比较规则与场景，真实模块效果待验证。", y=6.45, size=14)

# ---------------- 14 ----------------
s = new_slide("研究问题：怎样判定修好了，额度先给谁？", "创新二：可信验收驱动的自愈与迁移调度")
bullets(s, [
    "例子：定位器失效、等待超时、断言失败——不同故障需要不同修法",
    "问题一：「删掉失败断言也能让脚本变绿」，只看复测通过会把虚假修复算成功",
    "问题二：只剩几次模型调用时，先给哪个故障",
    "有效修复 = 目标测试通过 + 断言保留 + 独立回归通过 + 非虚假通过",
])

# ---------------- 15 ----------------
s = new_slide("现有方法与本研究的区别", "创新二：可信验收驱动的自愈与迁移调度")
table(s, [
    ["现有方法", "怎样做", "与本研究的区别"],
    ["Similo 相似度定位", "用多个元素属性的加权相似度找回目标元素", "本研究在多种修复策略及待修故障间选择；Similo 可作为定位器子集的外部对照（TOSEM 2023）"],
    ["LLM 辅助定位", "VON Similo LLM 从候选元素中判断最可能目标", "本研究还要独立验收修复，并决定模型调用先给哪条故障（STVR 2024）"],
    ["FIFO 与原版 LinUCB", "按到达顺序，或逐个故障独立打分", "直接调度基线；本研究让同一页面模板的故障共享反馈"],
], col_w=[2.6, 4.4, 5.1], size=14, row_h=1.1)

# ---------------- 16 ----------------
s = new_slide("问题建模与两项设计", "创新二：可信验收驱动的自愈与迁移调度")
table(s, [
    ["设计", "内容", "实现"],
    ["可信验收", "目标复测 + 独立回归 + 断言保留（不得删除或改为恒真）+ 编辑规模，输出 0–1 可信度并标记虚假通过", "repair_trust.py"],
    ["迁移调度", "已尝试故障的结果修正同模板、特征相近的待修故障得分", "budgeted_healing.py（transfer）"],
], col_w=[2.0, 7.2, 2.9], size=15, row_h=1.3)
note(s, "批量目标：调用次数不超过 B 时，尽量多完成真实有效的修复（相关：带背包约束的上下文老虎机，COLT 2016）", y=5.2, size=16)

# ---------------- 17 ----------------
s = new_slide("原算法：LinUCB 怎样评分和更新？", "创新二：可信验收驱动的自愈与迁移调度")
text(s, 0.6, 1.3, 12.1, 0.8, "θ̂_a = A_a⁻¹ b_a ,   score_a(x) = xᵀθ̂_a + α·√(xᵀ A_a⁻¹ x)", 22, True, BLUE, PP_ALIGN.CENTER, LIGHT, MSO_ANCHOR.MIDDLE)
text(s, 0.6, 2.3, 12.1, 0.8, "A_a ← A_a + x xᵀ ,   b_a ← b_a + r·x", 22, True, BLUE, PP_ALIGN.CENTER, LIGHT, MSO_ANCHOR.MIDDLE)
bullets(s, [
    "评分和更新来自原算法；本项目新增迁移项：γ·Σ s(x,x_k)(r_k − r̄) / (Σ s + 1)",
    "s：特征余弦相似度的四次方；同页面模板时取 1；r_k 为已尝试故障的验收反馈",
], y=3.4, size=18)

# ---------------- 18 ----------------
s = new_slide("项目设计一：可信验收", "创新二：可信验收驱动的自愈与迁移调度")
text(s, 0.6, 1.3, 12.1, 0.9, "trust = 1 − 0.4·[回归失败] − 0.2·[回归未跑] − min(0.3, 0.1·max(Δ行 − 2, 0))", 20, True, BLUE, PP_ALIGN.CENTER, LIGHT, MSO_ANCHOR.MIDDLE)
bullets(s, [
    "删除断言或把断言改为恒真 → 可信度强制为 0，标记为虚假通过",
    "目标复测未通过 → 可信度 0",
    "单脚本策略选择仍使用成本敏感奖励 r = r_目标 + r_回归 − 0.30c − 0.05(k−1)",
], y=2.6, size=18)

# ---------------- 19 ----------------
s = new_slide("项目设计二：共享调用预算的迁移调度", "创新二：可信验收驱动的自愈与迁移调度")
code(s, [
    "对全部故障运行相同的本地规则",
    "将未修好的故障加入候选池",
    "只要仍有候选且调用次数 < B：",
    "  得分 = LinUCB 得分 + 迁移项",
    "  取最高分故障，调用一次并扣减额度",
    "  可信验收：契约、复测、独立回归、非虚假",
    "  以验收结果更新 LinUCB，并记录该故障反馈",
], w=7.0, h=4.4, size=16)
text(s, 7.9, 1.3, 4.8, 4.4, [
    "消融组：",
    "• greedy：α = 0",
    "• budget_aware：α 随剩余额度衰减",
    "• transfer：只加迁移项",
    "• budget_transfer：两者结合",
    "",
    "对照：fifo、原版 LinUCB",
], 16, False, NAVY, fill=LIGHT)

# ---------------- 20 ----------------
s = new_slide("实验：模拟机制检验（200 个配对种子）", "创新二：可信验收驱动的自愈与迁移调度")
table(s, [
    ["额度", "FIFO", "原版 LinUCB", "迁移调度", "迁移 − LinUCB（95% 区间）"],
    ["10", "26.2", "27.3", "27.5", "+0.22 [+0.13, +0.33]"],
    ["20", "31.1", "33.5", "33.9", "+0.38 [+0.18, +0.59]"],
    ["40", "41.3", "44.4", "45.3", "+0.93 [+0.64, +1.24]"],
], y=1.25, col_w=[1.3, 1.8, 2.4, 2.2, 4.4], size=15, row_h=0.5)
bullets(s, [
    "H1 成立：只看复测变绿会多算 1.2 / 2.4 / 5.6 个修复，均为虚假通过；可信验收真实修复数不低于它",
    "H2 部分成立：迁移带来小幅稳定提升；预算感知 α 无收益（额度 40 时更差），完整组合不如单独迁移",
    "H3 成立：无模板结构的负对照中迁移无增益（区间跨 0）",
    "局限：合成数据，只检验机制；真实回放中各策略相同（模型提案均有效，排序无区分度）",
], y=3.5, h=3.3, size=15)
note(s, "待验证：≥100 条真实故障（含模型修得好/修不好），统计真实 LLM 提案的虚假修复率。", y=6.5, color=RED, size=14)

# ---------------- 21 ----------------
s = new_slide("已完成与证据缺口", "进展与计划")
text(s, 0.6, 1.3, 5.9, 4.9, [
    "已完成", "",
    "• 主流程已接通",
    "• Spree 26 个参考条目中 12 个绑定并通过浏览器测试",
    "• 奖励参数化（16 系数）与 Optuna 管线",
    "• PPO 四轮上限模拟复验（含不占优条件）",
    "• 可信验收模块、迁移调度、模拟机制检验与预先登记",
], 17, False, NAVY, fill=LIGHT)
text(s, 6.8, 1.3, 5.9, 4.9, [
    "待补证据", "",
    "• 与最终训练步数对齐的正式权重调优",
    "• 真实多轮同起点复验",
    "• 真实故障集上的调度与虚假修复率",
    "• 真实模型全链路（关闭 Mock）",
    "• 业务缺陷检出与人工复核",
    "• 需求文档与用例集扩充并冻结",
], 17, False, RED, fill=RGBColor(0xFD, 0xF0, 0xEE))

# ---------------- 22 ----------------
s = new_slide("下一步实验与验收", "进展与计划")
bullets(s, [
    "PPO：5 万步设置完成正式权重搜索（验证集与留出集分开），冻结入选权重，扩充真实三方对照",
    "自愈：故障集扩到至少 100 条（多模板、多类型、含他人编写部分）；验证集调参、测试集只用一次；统计真实虚假修复率",
    "项目全链路：关闭 Mock，验证同次运行中的真实用例修订与 LLM 自愈",
    "测试有效性：植入业务缺陷测检出率，人工复核 Auditor 判定",
    "登记：实验前提交预先登记文档（假设、指标、判据）到 git，之后不因结果修改",
], size=18)

# ---------------- 23 ----------------
s = new_slide("参考文献", "参考文献")
text(s, 0.6, 1.2, 12.1, 5.8, [
    "算法来源",
    "• PPO：Schulman 等，arXiv:1707.06347    • LinUCB：Li 等，WWW 2010",
    "• Optuna：Akiba 等，KDD 2019    • NSGA-II：Deb 等，IEEE TEC 2002",
    "实验方法",
    "• AutoRL 奖励搜索（Google Research）    • 强化学习调参研究，ICML 2023（Eimer 等）",
    "测试生成与执行约束",
    "• Web 表单测试生成，ACM TOSEM    • ChatUniTest，FSE Companion 2024    • Shielding，AAAI 2018",
    "Web 自愈与预算调度",
    "• Similo，ACM TOSEM 2023    • VON Similo LLM，STVR 2024    • 带背包约束的上下文老虎机，COLT 2016",
], 15)

OUT.parent.mkdir(parents=True, exist_ok=True)
prs.save(OUT)
print(OUT, count[0])
