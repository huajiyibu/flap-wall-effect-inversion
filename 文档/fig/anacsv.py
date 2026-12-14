import pandas as pd
p=r"C:\Users\huaji\xwechat_files\wxid_5dxysdza9mh222_0618\msg\file\2026-12\1-20261126172004.csv"
df=pd.read_csv(p,encoding="utf-8-sig")
print("shape",df.shape)
print("cols",df.columns.tolist())
ts=df.Time_Stamp.values
print("ts diffs",pd.Series(ts[1:]-ts[:-1]).value_counts().head().to_dict())
for c in ["CTRLOUT_THR","CTRLOUT_YAW","BatCurrent","BatVoltage","Flap_Freq"]:
    s=pd.to_numeric(df[c],errors="coerce")
    print(c,"min",s.min(),"max",s.max(),"nonzero",int((s.abs()>0).sum()))
print(df[["GYR_X","TAR_SPD_Z","ATT_PIT"]].describe().T)
