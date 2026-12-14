import pandas as pd, numpy as np

p = r"C:\Users\huaji\xwechat_files\wxid_5dxysdza9mh222_0618\msg\file\2026-12\1-20261126172004.csv"
df = pd.read_csv(p, encoding="utf-8-sig")
df = df.loc[:, [c for c in df.columns if not str(c).startswith("Unnamed")]]
fs = 200.0
fly = df[df.CTRLOUT_THR > 0].reset_index(drop=True)

for col in ["TAR_SPD_Z", "GYR_Z", "GYR_X"]:
    x = fly[col].values.astype(float)
    x = x - x.mean()
    w = np.hanning(len(x))
    X = np.abs(np.fft.rfft(x * w))
    f = np.fft.rfftfreq(len(x), d=1 / fs)
    m = f > 1
    idx = np.argsort(X[m])[-8:][::-1]
    print(col, "top peaks:", [(round(float(f[m][i]), 1), int(X[m][i])) for i in idx])

# 分段看 40-55 Hz
for col in ["TAR_SPD_Z", "GYR_Z"]:
    x = fly[col].values.astype(float); x -= x.mean()
    X = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    f = np.fft.rfftfreq(len(x), d=1 / fs)
    for lo, hi in [(18, 30), (35, 50), (50, 70)]:
        m = (f > lo) & (f < hi)
        print("%s %2d-%2d Hz 最大 %.0f @ %.1f" % (col, lo, hi, X[m].max(), f[m][np.argmax(X[m])]))

print("\nTAR_SPD_Z 原始序列前 20 点:", np.round(fly.TAR_SPD_Z.values[:20], 2))
print("GYR_Z 原始序列前 20 点:", fly.GYR_Z.values[:20])
