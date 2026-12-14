import pandas as pd, numpy as np

p = r"C:\Users\huaji\xwechat_files\wxid_5dxysdza9mh222_0618\msg\file\2026-12\1-20261126172004.csv"
df = pd.read_csv(p, encoding="utf-8-sig")
df = df.loc[:, [c for c in df.columns if not str(c).startswith("Unnamed")]]
fs = 200.0

fly = df[df.CTRLOUT_THR > 0].reset_index(drop=True)
f_thr = fly.CTRLOUT_THR.values / 100.0
print("飞行段 THR 中位 %.1f Hz, 20-27Hz 占比 %.0f%%" % (np.median(f_thr), 100 * np.mean((f_thr > 20) & (f_thr < 27))))

for col in ["TAR_SPD_Z", "TAR_SPD_X", "TAR_SPD_Y", "GYR_X", "GYR_Y", "GYR_Z"]:
    x = fly[col].values.astype(float)
    x = x - x.mean()
    w = np.hanning(len(x))
    X = np.abs(np.fft.rfft(x * w)) ** 2
    f = np.fft.rfftfreq(len(x), d=1 / fs)
    tot = X[f > 1].sum()
    band = X[(f > 18) & (f < 30)].sum()
    low = X[(f > 1) & (f < 5)].sum()
    print("%-10s 总功率 %10.0f | 1-5Hz %5.1f%% | 18-30Hz %5.1f%% | 峰值频率 %.1f Hz"
          % (col, tot, 100 * low / tot, 100 * band / tot, f[np.argmax(X * (f > 1))]))

# 在 20-27Hz 内找峰
print("\n20–27 Hz 内各通道最大幅值:")
for col in ["TAR_SPD_Z", "TAR_SPD_X", "GYR_X", "GYR_Y", "GYR_Z"]:
    x = fly[col].values.astype(float)
    x = x - x.mean()
    w = np.hanning(len(x))
    X = np.abs(np.fft.rfft(x * w))
    f = np.fft.rfftfreq(len(x), d=1 / fs)
    m = (f > 20) & (f < 27)
    print("  %-10s %.0f  @ %.1f Hz   (全谱最大 %.0f)" % (col, X[m].max(), f[m][np.argmax(X[m])], X.max()))
