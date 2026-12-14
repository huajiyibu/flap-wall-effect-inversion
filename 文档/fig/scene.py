import os
from PIL import Image, ImageDraw, ImageFont

SS = 3
W, H = 1500, 830
img = Image.new("RGB", (W * SS, H * SS), "white")
d = ImageDraw.Draw(img)

fp = next((c for c in ["C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf"] if os.path.exists(c)), None)
def F(sz): return ImageFont.truetype(fp, sz * SS) if fp else ImageFont.load_default()
f_lab, f_small, f_big = F(26), F(21), F(52)
def S(*v): return [x * SS for x in v]

GROUND = 700
DARK, MID, LIGHT = "#1f2d3a", "#4a5c6b", "#9fb0bd"
bx = 700

# ground
d.line(S(50, GROUND, 1450, GROUND), fill=DARK, width=5 * SS)
for x in range(50, 1451, 26):
    d.line(S(x, GROUND + 4, x - 13, GROUND + 20), fill=LIGHT, width=2 * SS)
d.text(S(56, GROUND + 26), "地面", font=f_small, fill=MID)

# ---------- hummingbird silhouette from asset ----------
SRC = (r"C:\Users\huaji\Desktop\大学生活\项目\扑翼壁面效应反演\images\hummingbird"
       r"\Black Silhouette Hummingbird, Vector, Flying, Elegant, Nature PNG - pngmart.com.png")
hb = Image.open(SRC).convert("RGBA")
a = hb.split()[3]
if a.getextrema() == (255, 255):
    a = hb.convert("L").point(lambda v: 255 - v)
hb = Image.new("RGBA", hb.size, (27, 37, 46, 255))
hb.putalpha(a)
hb = hb.crop(hb.getbbox())

TW = 268 * SS
TH = int(hb.size[1] * TW / hb.size[0])
hb = hb.resize((TW, TH), Image.LANCZOS)
BIRD_BOTTOM = 600
top = BIRD_BOTTOM * SS - TH
img.paste(hb, (bx * SS - TW // 2, top), hb)

d.text(S(bx - 96, 200), "扑翼样机（悬停）", font=f_lab, fill=DARK)

# height arrow
ax = bx - 70
d.line(S(ax, BIRD_BOTTOM, ax, GROUND - 4), fill="#c0392b", width=4 * SS)
d.polygon(S(ax, BIRD_BOTTOM, ax - 11, BIRD_BOTTOM + 20, ax + 11, BIRD_BOTTOM + 20), fill="#c0392b")
d.polygon(S(ax, GROUND - 4, ax - 11, GROUND - 24, ax + 11, GROUND - 24), fill="#c0392b")
d.text(S(ax + 22, BIRD_BOTTOM + 22), "H", font=f_big, fill="#c0392b")

# ---------- cameras ----------
def camera(cx, cy):
    w, h = 76, 52
    d.rounded_rectangle(S(cx - w // 2, cy - h // 2, cx + w // 2, cy + h // 2), radius=8 * SS,
                        fill="#eef3f8", outline=DARK, width=3 * SS)
    d.ellipse(S(cx - 15, cy - 15, cx + 15, cy + 15), fill="#dde6ee", outline=DARK, width=3 * SS)
    d.ellipse(S(cx - 7, cy - 7, cx + 7, cy + 7), fill=DARK)
    for dx in (0, -30, 30):
        d.line(S(cx, cy + h // 2, cx + dx, GROUND), fill=MID, width=4 * SS)

cams = [(215, 300), (455, 282), (1015, 300)]
for cx, cy in cams:
    for t in range(0, 100, 3):
        x = cx + (bx - cx) * t / 100
        y = cy + (510 - cy) * t / 100
        d.ellipse(S(x - 2.2, y - 2.2, x + 2.2, y + 2.2), fill="#7fb3d5")
    camera(cx, cy)

d.text(S(120, 210), "动捕摄像机", font=f_small, fill=MID)

# ---------- cable ----------
cy0 = GROUND - 12
d.line(S(215, cy0, 455, cy0, 1015, cy0, 1150, cy0), fill="#2c3e50", width=3 * SS)
d.line(S(1150, cy0, 1150, 566, 1182, 566), fill="#2c3e50", width=3 * SS)
for x in (455, 1015):
    d.ellipse(S(x - 4, cy0 - 4, x + 4, cy0 + 4), fill="#2c3e50")

# ---------- desk + computer ----------
d.rectangle(S(1150, 560, 1450, 582), fill="#dfe7ee", outline=DARK, width=3 * SS)
d.line(S(1174, 582, 1174, GROUND), fill=MID, width=5 * SS)
d.line(S(1426, 582, 1426, GROUND), fill=MID, width=5 * SS)
d.rounded_rectangle(S(1182, 366, 1418, 560), radius=10 * SS, fill="#20303d", outline=DARK, width=4 * SS)
d.rounded_rectangle(S(1194, 378, 1406, 536), radius=6 * SS, fill="#f7fafc")
d.text(S(1248, 412), "H = ?", font=f_big, fill="#c0392b")

img = img.resize((W, H), Image.LANCZOS).crop((0, 150, W, H))
img.save(r"fig\scene.png")
print("ok", img.size)
