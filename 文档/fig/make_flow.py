import os
from PIL import Image, ImageDraw, ImageFont

W, H = 1400, 1260
img = Image.new("RGB", (W, H), "white")
d = ImageDraw.Draw(img)

cands = ["C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf"]
fp = next((c for c in cands if os.path.exists(c)), None)
def F(sz):
    return ImageFont.truetype(fp, sz) if fp else ImageFont.load_default()

f_main = F(26)

def box(cx, cy, w, h, text, fs=f_main, fill="#f2f5f9", outline="#31475e"):
    x0, y0 = cx - w // 2, cy - h // 2
    d.rounded_rectangle([x0, y0, x0 + w, y0 + h], radius=14, fill=fill, outline=outline, width=3)
    lines = text.split("\n")
    lh = fs.size + 8
    total = len(lines) * lh
    for i, ln in enumerate(lines):
        bb = d.textbbox((0, 0), ln, font=fs)
        d.text((cx - (bb[2] - bb[0]) / 2, cy - total / 2 + i * lh + 2), ln, font=fs, fill="#10202e")

def arrow(x1, y1, x2, y2, col="#31475e", w=3):
    import math
    d.line([x1, y1, x2, y2], fill=col, width=w)
    ang = math.atan2(y2 - y1, x2 - x1)
    L, a = 16, 0.42
    d.polygon([(x2, y2),
               (x2 - L * math.cos(ang - a), y2 - L * math.sin(ang - a)),
               (x2 - L * math.cos(ang + a), y2 - L * math.sin(ang + a))], fill=col)

box(540, 60, 460, 58, "原始信号（11 路）")
box(540, 165, 460, 58, "① 时间对齐")
box(540, 270, 460, 58, "② 姿态解算  R(t)（陀螺 + 加速度）")
box(540, 385, 660, 66, "③ F_w = m·R·f_b      P = U·I      φ = θ_m / 2π")
box(280, 535, 360, 70, "④ 低通 + 姿态补偿\n（慢通路）")
box(790, 535, 380, 70, "⑤ 相位分箱平均\n（快通路，N = 64）")
box(1210, 535, 300, 70, "⑥ 远地标定\nμ , σ")
box(280, 680, 360, 64, "P_norm 、a_z 、θ 、f")
box(790, 680, 380, 64, "Fz_norm(φ) × 64")
box(790, 820, 400, 64, "⑦ 信息变换  I = (F − μ)² / 2σ²")
box(540, 950, 580, 58, "⑧ 拼接 + 标准化 → 132 维")
box(540, 1055, 580, 58, "MLP  132 → 128 → 64 → 1")
box(540, 1155, 300, 58, "离地高度 Ĥ", fill="#e8f0e8")

arrow(540, 89, 540, 134)
arrow(540, 194, 540, 239)
arrow(540, 299, 540, 350)
arrow(430, 418, 320, 498)
arrow(650, 418, 750, 498)
arrow(280, 570, 280, 646)
arrow(790, 570, 790, 646)
arrow(1210, 570, 1210, 820)
arrow(1210, 820, 995, 820)
arrow(790, 712, 790, 786)
arrow(700, 852, 640, 919)
arrow(280, 712, 360, 919)
arrow(540, 979, 540, 1024)
arrow(540, 1084, 540, 1124)

img.save(r"fig\signal_flow.png")
print("ok", img.size)
