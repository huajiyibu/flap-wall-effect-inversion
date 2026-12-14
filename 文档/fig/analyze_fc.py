import pandas as pd, numpy as np

p = r"C:\Users\huaji\xwechat_files\wxid_5dxysdza9mh222_0618\msg\file\2026-12\1-20261126172004.csv"
df = pd.read_csv(p, encoding="utf-8-sig")
df = df.loc[:, [c for c in df.columns if not str(c).startswith("Unnamed")]]


def t2s(s):
    h, m, sec, ms = str(s).split(":")
    return int(h) * 3600 + int(m) * 60 + int(sec) + int(ms) / 1000.0


t = df.Time.map(t2s).values
dt = np.diff(t)
print("Time 跨度 %.2f s" % (t[-1] - t[0]))
print("dt 中位数 %.5f s -> fs=%.1f Hz" % (np.median(dt), 1 / np.median(dt)))
print("dt 分布", pd.Series(np.round(dt, 4)).value_counts().head(4).to_dict())
print("Time_Stamp 跨度", df.Time_Stamp.iloc[-1] - df.Time_Stamp.iloc[0],
      "-> 单位 %.3f ms" % (1000 * (t[-1] - t[0]) / (df.Time_Stamp.iloc[-1] - df.Time_Stamp.iloc[0])))

fs = 1 / np.median(dt)
fly = df[df.CTRLOUT_THR > 0].reset_index(drop=True)
print("\n飞行段 %d 点 ≈ %.2f s；THR/100: %.2f–%.2f Hz"
      % (len(fly), len(fly) / fs, fly.CTRLOUT_THR.min() / 100, fly.CTRLOUT_THR.max() / 100))

for col in ["TAR_SPD_Z", "TAR_SPD_X", "GYR_X", "GYR_Y", "GYR_Z", "ATT_PIT", "ATT_ROL"]:
    x = fly[col].values.astype(float)
    x = x - x.mean()
    w = np.hanning(len(x))
    X = np.abs(np.fft.rfft(x * w))
    f = np.fft.rfftfreq(len(x), d=1 / fs)
    m = f > 2
    idx = np.argsort(X[m])[-3:][::-1]
    print("%-10s 主峰 %s" % (col, [(round(float(f[m][i]), 1), int(X[m][i])) for i in idx]))
