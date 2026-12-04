import sys; sys.path.insert(0, "../basket")
from common import *
import config as C
A = load_app()
d = pickle.load(open("../basket/pre_splice.pkl", "rb")); P, E, raw = d["P"], d["E"], d["raw"]
n = P["n"]; HS = n - int(round(n * 0.25)); W0 = P["min_warmup"]
HL = 1260
P["pe_pct"] = A.adaptive_percentile(raw.NIFTY50_PE.values, half_life=HL)
P["ey_pct"] = A.adaptive_percentile(raw.NIFTY50_EY.values, half_life=HL)
for v in E: P["var"][v]["pct"] = A.adaptive_percentile(raw[v].values, half_life=HL)
F = {h: fwd(raw.NIFTY.to_numpy(float), h) for h in H_ALL}
def sig(vs, aw=0.5):
    s = raw_mood(P, vs, mode="anchor" if not vs else "engine", anchor_w=aw).copy(); s[:W0] = np.nan; return s   # no OU step
anchor = sig([])
dparts = [(W0 + off, nb) for off in range(0, 200, 25) for nb in (4, 6, 8, 10)]
hparts = [(HS + off, nb) for off in range(0, 125, 20) for nb in (4, 6, 8)]
yrs = raw.DATE.dt.year.to_numpy()
YB = [(max(int(np.where(yrs == y)[0][0]), W0), int(np.where(yrs == y)[0][-1]) + 1) for y in range(2007, 2027)]
Ad = np.array([score(anchor, F, a, HS, nb=nb)[0] for a, nb in dparts]); Ah = np.array([score(anchor, F, a, n, H_VAL, nb=nb)[0] for a, nb in hparts])
Ay = np.array([rho(anchor[a:b], F[60][a:b]) for a, b in YB])
print(f"new anchor alone (spliced, hl {HL}, no OU): dev {Ad.mean():.3f}  holdout {Ah.mean():.3f}")
res = lambda k: (list(E) if C.PREDICTOR_PROFILES[k]["predictors"] is None else [p for p in C.PREDICTOR_PROFILES[k]["predictors"] if p in E])
tests = {**{f"[profile] {k}": (res(k), 0.5) for k in C.PREDICTOR_PROFILES},
         "Broad @25%": (list(E), 0.75), "Broad @10%": (list(E), 0.9), "Measured @10%": (res("measured"), 0.9)}
tests.update({v: ([v], 0.5) for v in E})
rows = []
for k, (vs, aw) in tests.items():
    s = sig(vs, aw)
    dd = np.array([score(s, F, a, HS, nb=nb)[0] for a, nb in dparts]) - Ad
    hh = np.array([score(s, F, a, n, H_VAL, nb=nb)[0] for a, nb in hparts]) - Ah
    yy = np.array([rho(s[a:b], F[60][a:b]) for a, b in YB]) - Ay; yy = yy[np.isfinite(yy)]
    t = yy.mean() / (yy.std(ddof=1) / np.sqrt(len(yy)))
    rows.append(dict(name=k, dev=round(dd.mean(), 3), dev_win=f"{(dd>0).sum()}/{len(dd)}", hold=round(hh.mean(), 3), hold_win=f"{(hh>0).sum()}/{len(hh)}",
                     yr=f"{(yy>0).sum()}/{len(yy)}", t=round(t, 2), PASS="PASS" if ((dd>0).mean() >= .75 and (hh>0).mean() >= .75 and t >= 2) else ""))
T = pd.DataFrame(rows); pd.set_option("display.width", 200); pd.set_option("display.max_rows", 100)
print(T.to_string(index=False))
