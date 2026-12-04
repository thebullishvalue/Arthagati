import sys; sys.path.insert(0, "../basket")
from common import *
A = load_app()
d = pickle.load(open("../basket/pre.pkl", "rb")); P0, raw = d["P"], d["raw"]
n = P0["n"]; HS = n - int(round(n * 0.25)); W0 = P0["min_warmup"]
nifty = raw.NIFTY.to_numpy(float); F = {h: fwd(nifty, h) for h in H_ALL}
pe_raw = raw.NIFTY50_PE.to_numpy(float).copy()
i = int(raw.index[raw.DATE == pd.Timestamp("2021-03-31")][0])
f = (pe_raw[i] / pe_raw[i - 1]) / (nifty[i] / nifty[i - 1]); pe_spl = pe_raw.copy(); pe_spl[:i] *= f
dparts = [(W0 + off, nb) for off in range(0, 200, 25) for nb in (4, 6, 8, 10)]
hparts = [(HS + off, nb) for off in range(0, 125, 20) for nb in (4, 6, 8)]
yrs = raw.DATE.dt.year.to_numpy()
YB = [(max(int(np.where(yrs == y)[0][0]), W0), int(np.where(yrs == y)[0][-1]) + 1) for y in range(2007, 2027)]
def sig(pe, hl, scaling):
    pct_pe = A.adaptive_percentile(pe, half_life=hl); pct_ey = A.adaptive_percentile(100 / pe, half_life=hl)
    r = 0.5 * np.clip(0.5 * (1 - 2 * pct_pe), -1, 1) + 0.5 * np.clip(0.5 * (2 * pct_ey - 1), -1, 1)
    s = ou_scale(r) if scaling == "ou" else r.copy()
    s[:W0] = np.nan; return s
cur = sig(pe_raw, 252, "ou")
Yc = np.array([rho(cur[a:b], F[60][a:b]) for a, b in YB])
rows = []; store = {}
for spl, pe in (("no", pe_raw), ("yes", pe_spl)):
    for hl in (126, 252, 504, 756, 1008, 1260, 1764, 2520, 3780, 10**7):
        for sc in ("ou", "fixed"):
            s = sig(pe, hl, sc); store[(spl, hl, sc)] = s
            dv = np.array([score(s, F, a, HS, nb=nb)[0] for a, nb in dparts])
            ho = np.array([score(s, F, a, n, H_VAL, nb=nb)[0] for a, nb in hparts])
            _, dph = score(s, F, W0, HS); _, hph = score(s, F, HS, n)
            yy = np.array([rho(s[a:b], F[60][a:b]) for a, b in YB]) - Yc
            rows.append(dict(splice=spl, hl=("exp" if hl > 10**6 else hl), scaling=sc,
                             dev=round(dv.mean(), 3), d20=round(dph[20], 2), d60=round(dph[60], 2), d125=round(dph[125], 2), d250=round(dph[250], 2),
                             hold=round(ho.mean(), 3), h20=round(hph[20], 2), h60=round(hph[60], 2), h125=round(hph[125], 2), h250=round(hph[250], 2),
                             yr_better=f"{(yy > 0).sum()}/{len(yy)}", yr_t=(round(yy.mean() / (yy.std(ddof=1) / np.sqrt(len(yy))), 2) if yy.std() > 0 else np.nan)))
T = pd.DataFrame(rows); pd.set_option("display.width", 250); pd.set_option("display.max_rows", 100)
print(T.to_string(index=False)); T.to_pickle("grid.pkl"); pickle.dump(store, open("grid_sig.pkl", "wb"))
best = T.sort_values("dev", ascending=False).head(6)
print("\nTop 6 by DEVELOPMENT score only (the selection rule):"); print(best[["splice", "hl", "scaling", "dev", "hold", "yr_better", "yr_t"]].to_string(index=False))
