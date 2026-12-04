from common import *
d = pickle.load(open("pre.pkl", "rb")); P, E, raw = d["P"], d["E"], d["raw"]
import config as C
# 1. One-day valuation jumps not explained by the index.
r_n = raw.NIFTY.pct_change()
for col in ("NIFTY50_PE", "NIFTY50_PB", "NIFTY50_DY"):
    r = raw[col].pct_change(); gap = (r - (r_n if col != "NIFTY50_DY" else -r_n)).abs()
    big = raw.loc[gap > 0.08, ["DATE", col]].assign(move=r[gap > 0.08].round(3), nifty=r_n[gap > 0.08].round(3))
    print(col, "unexplained one-day moves >8%:", len(big)); print(big.head(8).to_string(index=False))
# 2. Predictor weight: the engine gives the predictor block a fixed 50%. Same consistency test at 25% and 10%.
n = P["n"]; HS = n - int(round(n * 0.25)); W0 = P["min_warmup"]
nifty = raw["NIFTY"].to_numpy(float); F = {h: fwd(nifty, h) for h in H_ALL}
anchor = mood(P, [], mode="anchor")
dparts = [(W0 + off, nb) for off in range(0, 200, 25) for nb in (4, 6, 8, 10)]
hparts = [(HS + off, nb) for off in range(0, 125, 20) for nb in (4, 6, 8)]
yrs = raw["DATE"].dt.year.to_numpy()
YB = [(max(int(np.where(yrs == y)[0][0]), W0), int(np.where(yrs == y)[0][-1]) + 1) for y in range(2007, 2027)]
YB = [(a, b) for a, b in YB if b - a >= 120]
Ad = np.array([score(anchor, F, s, HS, nb=nb)[0] for s, nb in dparts]); Ah = np.array([score(anchor, F, s, n, H_VAL, nb=nb)[0] for s, nb in hparts])
Ay = np.array([rho(anchor[a:b], F[60][a:b]) for a, b in YB])
res = lambda k: (list(E) if C.PREDICTOR_PROFILES[k]["predictors"] is None else [p for p in C.PREDICTOR_PROFILES[k]["predictors"] if p in E])
print("\npredictor-block weight sensitivity (vs anchor-only): dev wins · holdout wins · yearly t")
for k in ("measured", "broad", "valuation", "rates"):
    line = f"  {k:10s}"
    for aw in (0.5, 0.75, 0.9):
        s = mood(P, res(k), anchor_w=aw)
        dd = np.array([score(s, F, a, HS, nb=nb)[0] for a, nb in dparts]) - Ad
        hh = np.array([score(s, F, a, n, H_VAL, nb=nb)[0] for a, nb in hparts]) - Ah
        yy = np.array([rho(s[a:b], F[60][a:b]) for a, b in YB]) - Ay
        line += f" | {int(100*(1-aw))}%: {(dd>0).sum()}/{len(dd)} · {(hh>0).sum()}/{len(hh)} · t {yy.mean()/(yy.std(ddof=1)/np.sqrt(len(yy))):+.2f}"
    print(line)
