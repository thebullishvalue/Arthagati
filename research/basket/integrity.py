from common import *
d = pickle.load(open("pre.pkl", "rb")); raw, E = d["raw"], d["E"]
src = pd.read_csv(CSV, dtype=str); src.columns = [c.strip() for c in src.columns]
src["DATE"] = pd.to_datetime(src["DATE"], format="%d/%m/%Y", errors="coerce")
rows = []
for v in E + ["NIFTY50_PE"]:
    s = raw[v]; dts = raw["DATE"]
    first = dts[s.notna() & (s != 0)].iloc[0].date()
    ch = s.diff().fillna(0) != 0
    n_ch = int(ch.sum())
    last_ch = dts[ch].iloc[-1].date() if n_ch else None
    # raw blanks in the sheet (before the app's forward fill)
    rs = pd.to_numeric(src[v], errors="coerce") if v in src.columns else pd.Series(dtype=float)
    blank = float(rs.isna().mean() * 100) if len(rs) else np.nan
    zero = float((s == 0).mean() * 100)
    # longest flat run, in rows
    grp = (ch).cumsum(); run = int(grp.value_counts().max())
    rows.append(dict(col=v, first=str(first), changes=n_ch, chg_pct=round(100 * n_ch / len(s), 1),
                     longest_flat=run, last_change=str(last_ch), blank_pct=round(blank, 1), zero_pct=round(zero, 1),
                     lo=round(float(s.min()), 3), hi=round(float(s.max()), 3)))
T = pd.DataFrame(rows)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 100)
print(T.to_string(index=False))
