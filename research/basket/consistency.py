from common import *
d = pickle.load(open("pre.pkl", "rb")); P, E, raw = d["P"], d["E"], d["raw"]
import config as C
n = P["n"]; HS = n - int(round(n * 0.25)); W0 = P["min_warmup"]
nifty = raw["NIFTY"].to_numpy(float); F = {h: fwd(nifty, h) for h in H_ALL}
anchor = mood(P, [], mode="anchor")
dparts = [(W0 + off, nb) for off in range(0, 200, 25) for nb in (4, 6, 8, 10)]
hparts = [(HS + off, nb) for off in range(0, 125, 20) for nb in (4, 6, 8)]
yrs = raw["DATE"].dt.year.to_numpy()
YB = [(max(int(np.where(yrs == y)[0][0]), W0), int(np.where(yrs == y)[0][-1]) + 1) for y in range(2007, 2027)]
YB = [(a, b) for a, b in YB if b - a >= 120]
Ad = np.array([score(anchor, F, s, HS, nb=nb)[0] for s, nb in dparts])
Ah = np.array([score(anchor, F, s, n, H_VAL, nb=nb)[0] for s, nb in hparts])
Ay = np.array([rho(anchor[a:b], F[60][a:b]) for a, b in YB])
def test(sig):
    dd = np.array([score(sig, F, s, HS, nb=nb)[0] for s, nb in dparts]) - Ad
    hh = np.array([score(sig, F, s, n, H_VAL, nb=nb)[0] for s, nb in hparts]) - Ah
    yy = np.array([rho(sig[a:b], F[60][a:b]) for a, b in YB]) - Ay; yy = yy[np.isfinite(yy)]
    t = yy.mean() / (yy.std(ddof=1) / np.sqrt(len(yy)))
    ok = (dd > 0).mean() >= 0.75 and (hh > 0).mean() >= 0.75 and t >= 2
    return dict(dev=round(dd.mean(), 3), dev_win=f"{(dd > 0).sum()}/{len(dd)}", hold=round(hh.mean(), 3),
                hold_win=f"{(hh > 0).sum()}/{len(hh)}", yr_win=f"{(yy > 0).sum()}/{len(yy)}", yr_t=round(t, 2),
                PASS="PASS" if ok else "")
rows = []
for v in E: rows.append(dict(name=v, **test(mood(P, [v]))))
res = lambda k: (list(E) if C.PREDICTOR_PROFILES[k]["predictors"] is None else [p for p in C.PREDICTOR_PROFILES[k]["predictors"] if p in E])
for k in C.PREDICTOR_PROFILES: rows.append(dict(name=f"[profile] {k}", **test(mood(P, res(k)))))
cands = {"PB": ["NIFTY50_PB"], "PB+DY": ["NIFTY50_PB", "NIFTY50_DY"],
         "PB+DY+IN_REAL_Y": ["NIFTY50_PB", "NIFTY50_DY", "IN_REAL_Y"],
         "PB+US02Y": ["NIFTY50_PB", "US02Y"], "PB+IN10Y": ["NIFTY50_PB", "IN10Y"],
         "rates clean (IN10Y,US10Y,IN02Y,US02Y)": ["IN10Y", "US10Y", "IN02Y", "US02Y"],
         "broad minus breadth": [v for v in E if v not in {"AD_RATIO","A/(A+D)","DIFF AD_RATIO","2D AD_RATIO","3D AD_RATIO","5D AD_RATIO","REL_AD_RATIO","BREADTH","2D MA","3D MA","5D MA","8D MA","13D MA","21D MA","REL_BREADTH","COUNT"}]}
for k, vs in cands.items(): rows.append(dict(name=f"[candidate] {k}", **test(mood(P, vs))))
negpe = -raw["NIFTY50_PE"].to_numpy(float); negpe[:W0] = np.nan
rows.append(dict(name="[reference] raw −PE", **test(negpe)))
T = pd.DataFrame(rows); pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
print(f"{len(dparts)} dev partitions, {len(hparts)} holdout partitions, {len(YB)} yearly blocks (60D)")
print(T.to_string(index=False)); T.to_pickle("consistency.pkl")
