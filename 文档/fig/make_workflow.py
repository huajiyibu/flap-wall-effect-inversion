import os
from PIL import Image, ImageDraw, ImageFont

SS = 3
W, H = 1200, 1010
img = Image.new("RGB", (W * SS, H * SS), "white")
d = ImageDraw.Draw(img)

fp = next((c for c in ["C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf"] if os.path.exists(c)), None)
def F(sz): return ImageFont.truetype(fp, sz * SS) if fp else ImageFont.load_default()
f_main = F(26)
def S(*v): return [x * SS for x in v]

DARK = "#1f2d3a"

def box(cy, w, text, fill="#f2f5f9"):
    cx = 600
    h = 64
    d.rounded_rectangle(S(cx - w // 2, cy - h // 2, cx + w // 2, cy + h // 2),
                        radius=14 * SS, fill=fill, outline=DARK, width=3 * SS)
    bb = d.textbbox((0, 0), text, font=f_main)
    d.text((S(cx)[0] - (bb[2] - bb[0]) / 2, S(cy)[0] - (bb[3] - bb[1]) / 2 - 10), text,
           font=f_main, fill=DARK)

def arrow(y1, y2):
    d.line(S(600, y1, 600, y2), fill=DARK, width=3 * SS)
    d.polygon(S(600, y2, 588, y2 - 16, 612, y2 - 16), fill=DARK)

rows = [
    (60, 420, "原始信号（11 路）"),
    (170, 420, "① 时间对齐"),
    (280, 420, "② 姿态解算  R(t)"),
    (390, 700, "③ F_w = m·R·f_b      P = U·I      φ = θ_m / 2π"),
    (500, 480, "④ 按 φ 分箱，N = 64"),
    (610, 520, "⑤ 跨周期平均，M 个周期"),
    (720, 640, "⑥ 与远地基线比  r(φ)   或   I(φ)"),
    (830, 560, "⑦ 拼接 + 标准化 → 68 维"),
    (940, 520, "MLP → 离地高度 Ĥ"),
]
for i, (cy, w, t) in enumerate(rows):
    box(cy, w, t, fill="#e8f0e8" if i == len(rows) - 1 else "#f2f5f9")

for i in range(len(rows) - 1):
    arrow(rows[i][0] + 32, rows[i + 1][0] - 32)

img = img.resize((W, H), Image.LANCZOS)
img.save(r"fig\workflow.png")
print("ok", img.size)
