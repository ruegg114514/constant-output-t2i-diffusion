"""生成 3 分钟课程汇报 PPT（内容优先，版式简洁）。"""
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
OUT = HERE / "ConstantOutput_T2I_汇报.pptx"

BG = RGBColor(0x0F, 0x11, 0x17)
FG = RGBColor(0xE8, 0xEA, 0xF0)
MUTED = RGBColor(0x9A, 0xA3, 0xB5)
ACCENT = RGBColor(0x7C, 0x9C, 0xFF)
ACCENT2 = RGBColor(0xF0, 0xA8, 0x68)
OK = RGBColor(0x5E, 0xCF, 0x9A)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]
W, H = prs.slide_width, prs.slide_height


def slide():
    s = prs.slides.add_slide(BLANK)
    bg = s.shapes.add_shape(1, 0, 0, W, H)
    bg.fill.solid()
    bg.fill.fore_color.rgb = BG
    bg.line.fill.background()
    bg.shadow.inherit = False
    return s


def text(s, x, y, w, h, content, size=18, color=FG, bold=False,
         align=PP_ALIGN.LEFT, font="Microsoft YaHei", spacing=1.15):
    tb = s.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    for i, line in enumerate(content.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = spacing
        r = p.add_run()
        r.text = line
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = color
        r.font.name = font
    return tb


def title(s, t, sub=None):
    bar = s.shapes.add_shape(1, Inches(0.6), Inches(0.45), Inches(0.09), Inches(0.62))
    bar.fill.solid()
    bar.fill.fore_color.rgb = ACCENT
    bar.line.fill.background()
    bar.shadow.inherit = False
    text(s, Inches(0.85), Inches(0.4), Inches(11.8), Inches(0.7), t, size=30, bold=True)
    if sub:
        text(s, Inches(0.85), Inches(1.02), Inches(11.8), Inches(0.4), sub, size=14, color=MUTED)


def pic(s, path, x, y, max_w, max_h):
    from PIL import Image
    iw, ih = Image.open(path).size
    scale = min(max_w / iw, max_h / ih)
    w, h = int(iw * scale), int(ih * scale)
    return s.shapes.add_picture(str(path), x + int((max_w - w) / 2),
                                y + int((max_h - h) / 2), width=w, height=h)


def bullets(s, x, y, w, items, size=17, gap=14):
    tb = s.shapes.add_textbox(x, y, w, Inches(4.8))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, (k, v) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.line_spacing = 1.2
        p.space_after = Pt(gap)
        r1 = p.add_run()
        r1.text = k + "  "
        r1.font.size = Pt(size)
        r1.font.bold = True
        r1.font.color.rgb = ACCENT
        r1.font.name = "Microsoft YaHei"
        r2 = p.add_run()
        r2.text = v
        r2.font.size = Pt(size)
        r2.font.color.rgb = FG
        r2.font.name = "Microsoft YaHei"
    return tb


# ---------------- 1. 封面 ----------------
s = slide()
accent = s.shapes.add_shape(1, 0, Inches(4.15), W, Inches(0.05))
accent.fill.solid()
accent.fill.fore_color.rgb = ACCENT
accent.line.fill.background()
accent.shadow.inherit = False
text(s, Inches(1.0), Inches(1.9), Inches(11.3), Inches(1.1),
     "恒定输出文生图模型", size=54, bold=True)
text(s, Inches(1.0), Inches(3.05), Inches(11.3), Inches(0.7),
     "从零训练一个「只会画一张图」的扩散模型", size=25, color=ACCENT2)
text(s, Inches(1.0), Inches(4.6), Inches(11.3), Inches(1.6),
     "计算物理课程汇报  ·  单图训练 × Fokker–Planck 方程 × 去噪打分匹配\n"
     "github.com/ruegg114514/constant-output-t2i-diffusion",
     size=17, color=MUTED)

# ---------------- 2. 问题 ----------------
s = slide()
title(s, "我们要解决什么问题？")
text(s, Inches(0.9), Inches(1.45), Inches(5.7), Inches(1.0),
     "任意文本 → 同一张指定图片", size=28, bold=True, color=ACCENT2)
bullets(s, Inches(0.9), Inches(2.6), Inches(5.8), [
    ("难点", "为什么「直接 return 图片」不算数？"),
    ("要求", "输出必须经过完整的生成过程"),
    ("可证伪", "文本条件的影响必须能被量化"),
], size=16, gap=13)
pic(s, HERE / "assets" / "target_raw.png",
    Inches(7.0), Inches(1.45), Inches(5.4), Inches(4.9))

# ---------------- 3. 原理 ----------------
s = slide()
title(s, "核心原理：把生成变成解方程")
text(s, Inches(0.9), Inches(1.3), Inches(11.5), Inches(0.5),
     "前向加噪 = 热方程（把图溶进噪声）　　反向去噪 = 解逆过程（从噪声重构图）",
     size=16, color=ACCENT2)

box_w, box_h, box_y = Inches(3.55), Inches(2.45), Inches(2.15)
cards = [
    ("① 前向：加噪", "x_t = √(alpha_bar_t)·x₀ + √(1−alpha_bar_t)·ε", "已知公式，无需训练"),
    ("② 训练：学去噪", "L = ‖ε − ε_θ(x_t, t, c)‖²", "神经网络预测噪声"),
    ("③ 采样：反向", "DDIM 逐步去噪", "从纯噪声走到图像"),
]
for i, (head, formula, desc) in enumerate(cards):
    x = Inches(0.9) + i * (box_w + Inches(0.32))
    g = s.shapes.add_shape(1, x, box_y, box_w, box_h)
    g.fill.solid()
    g.fill.fore_color.rgb = RGBColor(0x1E, 0x22, 0x2D)
    g.line.color.rgb = RGBColor(0x2A, 0x2F, 0x3D)
    g.shadow.inherit = False
    text(s, x + Inches(0.2), box_y + Inches(0.16), box_w - Inches(0.4), Inches(0.4),
         head, size=16, bold=True, color=ACCENT)
    text(s, x + Inches(0.2), box_y + Inches(0.8), box_w - Inches(0.4), Inches(0.9),
         formula, size=13, color=ACCENT2)
    text(s, x + Inches(0.2), box_y + Inches(1.8), box_w - Inches(0.4), Inches(0.4),
         desc, size=12, color=MUTED)

text(s, Inches(0.9), Inches(5.0), Inches(11.5), Inches(1.6),
     "关键：训练时文本与图片是独立随机配对的 —— 文本对这张图不携带任何信息。\n"
     "所以最优去噪器必然忽略文本，这就是「恒定输出」的数学来源。",
     size=16, color=FG)

# ---------------- 4. 结果 ----------------
s = slide()
title(s, "实验结果", "任意 prompt、任意种子 → 始终是这一张图")
pic(s, HERE / "outputs" / "grid_prompts_labeled.png",
    Inches(0.55), Inches(1.5), Inches(12.3), Inches(3.95))
stats = [("输出间 RMSE", "0.00103"), ("ε 余弦相似度", "0.999994"),
         ("训练损失", "0.0043"), ("模型参数", "7.87 M")]
for i, (k, v) in enumerate(stats):
    x = Inches(0.9) + i * Inches(3.0)
    text(s, x, Inches(5.65), Inches(2.8), Inches(0.3), k, size=12, color=MUTED)
    text(s, x, Inches(5.95), Inches(2.8), Inches(0.5), v, size=23, bold=True, color=OK)

# ---------------- 5. 细节丢失 ----------------
s = slide()
title(s, "发现并修复的问题：输出细节丢失")
text(s, Inches(0.9), Inches(1.25), Inches(11.5), Inches(0.4),
     "量化对比：同一 checkpoint，只改采样方式", size=14, color=MUTED)

rows = [
    ("修复前（投影时间点错误 + 中值滤波）", "0.0645", "55%", RGBColor(0xFF, 0x6B, 0x6B)),
    ("修复后（正式输出）", "0.0069", "99.5%", OK),
    ("修复后（界面默认 60 步）", "0.0039", "99.5%", OK),
]
hdrs = ["配置", "RMSE ↓", "高频细节保留 ↑"]
col_x = [Inches(0.9), Inches(7.7), Inches(9.9)]
for j, h in enumerate(hdrs):
    text(s, col_x[j], Inches(1.75), Inches(2.4), Inches(0.3), h,
         size=12, color=MUTED, bold=True)
for i, (name, rmse, hf, col) in enumerate(rows):
    y = Inches(2.15) + i * Inches(0.68)
    ln = s.shapes.add_shape(1, Inches(0.85), y, Inches(11.55), Inches(0.015))
    ln.fill.solid()
    ln.fill.fore_color.rgb = RGBColor(0x2A, 0x2F, 0x3D)
    ln.line.fill.background()
    ln.shadow.inherit = False
    text(s, col_x[0], y + Inches(0.1), Inches(6.6), Inches(0.4), name, size=14, color=FG)
    text(s, col_x[1], y + Inches(0.1), Inches(2.0), Inches(0.4), rmse, size=14, bold=True, color=col)
    text(s, col_x[2], y + Inches(0.1), Inches(1.6), Inches(0.4), hf, size=14, bold=True, color=col)

text(s, Inches(0.9), Inches(4.35), Inches(11.5), Inches(2.4),
     "① 投影锚点用错时间步：DDIM 已把状态更新到 t−1，却仍按 t 时刻的系数拉回\n"
     "　　每一步都多注入一份噪声，累积后抹平细节\n"
     "② 默认 3×3 中值滤波：原本用于压椒盐噪声，投影修好后只剩副作用\n"
     "　　实测砍掉约 45% 高频细节", size=15, color=FG)

# ---------------- 6. 结论 ----------------
s = slide()
title(s, "结论与收获")
bullets(s, Inches(0.9), Inches(1.4), Inches(11.4), [
    ("数学必然", "文本与图像独立采样 ⇒ 互信息为 0 ⇒ 最优去噪器与文本无关"),
    ("不是 bug", "恒定输出由数据构造决定，可推导、可测量、可复现"),
    ("物理联系", "生成建模 = Fokker–Planck 方程的伴随问题，神经网络当 PDE 求解器"),
    ("工程教训", "训练 loss 低不等于输出正确，必须做端到端采样验证"),
], size=18, gap=22)

text(s, Inches(0.9), Inches(5.65), Inches(11.4), Inches(0.9),
     "github.com/ruegg114514/constant-output-t2i-diffusion",
     size=18, bold=True, color=ACCENT)

prs.save(OUT)
print("saved", OUT)
