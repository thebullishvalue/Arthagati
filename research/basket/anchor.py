from common import *
A = load_app()
d = pickle.load(open("pre.pkl", "rb")); P, raw = d["P"], d["raw"]
n = P["n"]; HS = n - int(round(n * 0.25)); W0 = P["min_warmup"]
nifty = raw["NIFTY"].to_numpy(float); F = {h: fwd(nifty, h) for h in H_ALL}
pe = raw["NIFTY50_PE"].to_numpy(float)
yrs = raw["DATE"].dt.year.to_numpy()
YB = [(max(int(np.where(yrs == y)[0][0]), W0), int(np.where(yrs == y)[0][-1]) + 1) for y in range(2007, 2027)]
YB = [(a, b) for a, b in YB if b - a >= 120]
def row(name, s, ref=None):
    s = s.copy(); s[:W0] = np.nan
    y = np.array([rho(s[a:b], F[60][a:b]) for a, b in YB])
    out = dict(variant=name, dev=round(score(s, F, W0, HS)[0], 3), hold=round(score(s, F, HS, n, H_VAL)[0], 3),
               h250_hold=round(score(s, F, HS, n)[1][250], 2), yr60_mean=round(np.nanmean(y), 3))
    if ref is not None:
        dd = y - ref; out["yr_vs_current"] = f"{(dd > 0).sum()}/{len(dd)}, t {dd.mean() / (dd.std(ddof=1) / np.sqrt(len(dd))):+.2f}"
    return out, y
cur, ycur = row("current: percentile hl 252 → OU scale", ou_scale(0.5 * (1 - 2 * P["pe_pct"])))
rows = [cur]
for hl in (504, 1260, 2520, 10**7):
    pct = A.adaptive_percentile(pe, half_life=hl)
    nm = "expanding" if hl > 10**6 else str(hl)
    rows.append(row(f"percentile hl {nm} → OU scale", ou_scale(0.5 * (1 - 2 * pct)), ycur)[0])
    if hl in (1260,):
        rows.append(row(f"percentile hl {nm}, no OU step", 1 - 2 * pct, ycur)[0])
rows.append(row("percentile hl 252, no OU step", 1 - 2 * P["pe_pct"], ycur)[0])
rows.append(row("raw −PE level", -pe, ycur)[0])
rows.append(row("raw EY (100/PE)", 100 / pe, ycur)[0])
pd.set_option("display.width", 220); print(pd.DataFrame(rows).to_string(index=False))
# Structural break check: NSE's switch to consolidated earnings (April 2021).
w = raw[(raw.DATE >= "2021-03-15") & (raw.DATE <= "2021-04-15")][["DATE", "NIFTY50_PE", "NIFTY"]]
j = w.NIFTY50_PE.diff().abs().idxmax(); print("\nlargest PE step around Apr-2021:", w.loc[j - 1:j + 1].to_string(index=False))
