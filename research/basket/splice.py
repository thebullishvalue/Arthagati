from common import *
A, C, raw0 = setup()
raw = raw0.copy()
def splice(col, date):
    i = int(raw.index[raw.DATE == pd.Timestamp(date)][0])
    f = (raw[col].iloc[i] / raw[col].iloc[i - 1]) / (raw.NIFTY.iloc[i] / raw.NIFTY.iloc[i - 1])
    raw.loc[: i - 1, col] *= f
    print(f"spliced {col} before {date} by x{f:.4f}")
splice("NIFTY50_PE", "2021-03-31"); splice("NIFTY50_PB", "2023-09-29")
raw["NIFTY50_EY"] = 100.0 / raw["NIFTY50_PE"]
E = eligible(raw, C); P = precompute(A, C, raw, E)
pickle.dump(dict(P=P, E=E, raw=raw), open("pre_splice.pkl", "wb"))
