from common import *
import config as C, sys
rows = []
for tag, f in (("as in sheet", "pre.pkl"), ("spliced", "pre_splice.pkl")):
    d = pickle.load(open(f, "rb")); P, E, raw = d["P"], d["E"], d["raw"]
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
    negpe = -raw["NIFTY50_PE"].to_numpy(float); negpe[:W0] = np.nan
    S = {"anchor-only": anchor, "raw −PE": negpe, "PB": mood(P, ["NIFTY50_PB"]),
         **{k: mood(P, res(k)) for k in ("measured", "broad", "valuation", "legacy_29")},
         "broad @10%": mood(P, list(E), anchor_w=0.9), "broad @25%": mood(P, list(E), anchor_w=0.75)}
    for k, s in S.items():
        dd = np.array([score(s, F, a, HS, nb=nb)[0] for a, nb in dparts]); hh = np.array([score(s, F, a, n, H_VAL, nb=nb)[0] for a, nb in hparts])
        yy = np.array([rho(s[a:b], F[60][a:b]) for a, b in YB]) - Ay
        rows.append(dict(data=tag, signal=k, dev=round(dd.mean(), 3), hold=round(hh.mean(), 3),
                         d_vs_anchor=round((dd - Ad).mean(), 3), d_win=f"{((dd - Ad) > 0).sum()}/{len(dd)}",
                         h_vs_anchor=round((hh - Ah).mean(), 3), h_win=f"{((hh - Ah) > 0).sum()}/{len(hh)}",
                         yr_t=round(yy.mean() / (yy.std(ddof=1) / np.sqrt(len(yy))), 2) if k != "anchor-only" else np.nan))
pd.set_option("display.width", 220); print(pd.DataFrame(rows).to_string(index=False))
