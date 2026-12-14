import pandas as pd, numpy as np

p = r"C:\Users\huaji\xwechat_files\wxid_5dxysdza9mh222_0618\msg\file\2026-12\1-20261126172004.csv"
df = pd.read_csv(p, encoding="utf-8-sig")
df = df.loc[:, [c for c in df.columns if not str(c).startswith("Unnamed")]]
fs = 200.0

d = df[(df.CTRLOUT_THR > 1800) & (df.CTRLOUT_THR < 2800)].reset_index(drop=True)
print("飞行段 %d 点 = %.2f s" % (len(d), len(d) / fs))

f_hz = d.CTRLOUT_THR.values / 100.0
U = d.BatVoltage.values.astype(float)
I = d.CTRLOUT_YAW.values.astype(float) / 100.0
P = U * I
az = d.TAR_SPD_Z.values.astype(float) * 0.0981
gz = d.GYR_Z.values.astype(float)

W, S = 200, 100
rows = []
for s in range(0, len(d) - W, S):
    sl = slice(s, s + W)
    f0 = np.median(f_hz[sl])
    x = gz[sl] - gz[sl].mean()
    X = np.abs(np.fft.rfft(x * np.hanning(W)))
    fr = np.fft.rfftfreq(W, d=1 / fs)
    amp = []
    for k in (1, 2, 3):
        m = (fr > k * f0 - 1.5) & (fr < k * f0 + 1.5)
        amp.append(X[m].max() if m.any() else 0.0)
    rows.append(dict(
        t=s / fs, f=f0, P=P[sl].mean(), P_f3=P[sl].mean() / f0 ** 3,
        az=az[sl].mean(), az_sd=az[sl].std(),
        pit=d.ATT_PIT.values[sl].mean(), rol=d.ATT_ROL.values[sl].mean(),
        g_rms=gz[sl].std(),
        A1=amp[0], A2=amp[1], A3=amp[2],
        r21=amp[1] / amp[0] if amp[0] else 0, r31=amp[2] / amp[0] if amp[0] else 0,
        eng=((fr > 15) & (fr < 35)).sum() and X[(fr > 15) & (fr < 35)].sum() / X.sum(),
    ))

w = pd.DataFrame(rows)
print("窗口数", len(w))
print(w.head(4).round(3).to_string(index=False))
print("\n各特征范围:")
print(w.drop(columns="t").describe().loc[["mean", "std", "min", "max"]].round(3).to_string())
