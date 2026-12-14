from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, Border, Side, PatternFill
from openpyxl.utils import get_column_letter

rows = [
    ("序号", "物理量", "来源", "原始形式", "数量"),
    (1, "比力 x", "IMU 加速度计", "f_b, m/s²", 1),
    (2, "比力 y", "IMU 加速度计", "同上", 1),
    (3, "比力 z", "IMU 加速度计", "同上", 1),
    (4, "角速度 x", "IMU 陀螺", "ω_b, rad/s", 1),
    (5, "角速度 y", "IMU 陀螺", "同上", 1),
    (6, "角速度 z", "IMU 陀螺", "同上", 1),
    (7, "标记点坐标（4 点）", "动捕", "每点 x, y, z，mm", 12),
    (8, "电机电压", "机载", "U, V", 1),
    (9, "电机电流", "机载", "I, A", 1),
    (10, "电机转角 / 霍尔脉冲", "机载 ESC", "θ_m 或脉冲", 1),
    (11, "时间戳", "采集系统", "t", 1),
]

wb = Workbook()
ws = wb.active
ws.title = "测量量清单"

for r in rows:
    ws.append(list(r))

thin = Side(style="thin", color="9AA7B4")
border = Border(left=thin, right=thin, top=thin, bottom=thin)

for c in ws[1]:
    c.font = Font(name="微软雅黑", size=12, bold=True, color="FFFFFF")
    c.fill = PatternFill("solid", fgColor="2F4B66")
    c.alignment = Alignment(horizontal="center", vertical="center")

for row in ws.iter_rows(min_row=2, max_row=ws.max_row, max_col=5):
    for c in row:
        c.font = Font(name="微软雅黑", size=11)
        c.alignment = Alignment(horizontal="center", vertical="center")
        c.border = border
for c in ws[1]:
    c.border = border

widths = [8, 22, 16, 22, 8]
for i, w in enumerate(widths, start=1):
    ws.column_dimensions[get_column_letter(i)].width = w

ws.row_dimensions[1].height = 26
for i in range(2, ws.max_row + 1):
    ws.row_dimensions[i].height = 22

wb.save(r"数据清单.xlsx")
print("ok")
