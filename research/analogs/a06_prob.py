"""Honest probabilities? Brier skill against climatology (the historical share of up-moves known that day), and
calibration, for: the app's analogs (k=10), Mood-nearest k=100, the Mood decile, and a walk-forward logistic model
of P(up) on the Mood Score's percentile. Every day from 2009-11-13; pools stop at t-90, as the app's do."""
from acommon import *
full = load(); N = len(full); nifty = full.NIFTY.to_numpy(float); mood = full.Mood_Score.to_numpy(float)
W = pickle.load(open("walk.pkl", "rb")); ts = W["ts"]; W0 = int(full.Is_Warmup.to_numpy().sum())
yrs = full.DATE.dt.year.to_numpy()[ts]; hold = full.DATE.to_numpy()[ts] >= np.datetime64(HS_DATE)
from scipy.optimize import minimize
def logit_fit(x, y):
    X = np.column_stack([np.ones_like(x), x])
    f = lambda b: np.sum(np.logaddexp(0, X @ b) - y * (X @ b)) + 1e-3 * b @ b
    g = lambda b: X.T @ (1 / (1 + np.exp(-(X @ b))) - y) + 2e-3 * b
    return minimize(f, np.zeros(2), jac=g, method="L-BFGS-B").x
for h in (20, 60, 90):
    FWh = fwd(nifty, h); re = FWh[ts]; up = (re > 0).astype(float); ok = np.isfinite(re)
    P = {k: np.full(len(ts), np.nan) for k in ("climatology", "app analogs k=10", "Mood-nearest k=100", "Mood decile", "logistic on Mood pct")}
    P["app analogs k=10"] = np.array([np.mean(FWh[c] > 0) for c in W["app"]])
    beta = None
    for i, t in enumerate(ts):
        pos = np.arange(W0, t + 1 - TAIL); y = (FWh[pos] > 0).astype(float); P["climatology"][i] = y.mean()
        # Mood-nearest, k=100, separated
        o = np.argsort(np.abs(mood[pos] - mood[t]), kind="stable"); c = []
        for j in o:
            p = pos[j]
            for q in c:
                if abs(p - q) < SEP: break
            else:
                c.append(p)
                if len(c) >= 100: break
        P["Mood-nearest k=100"][i] = np.mean(FWh[np.array(c)] > 0)
        qs = np.quantile(mood[pos], np.linspace(0, 1, 11)); b = np.clip(np.searchsorted(qs, mood[t], side="right") - 1, 0, 9)
        P["Mood decile"][i] = y[(mood[pos] >= qs[b]) & (mood[pos] <= qs[b + 1])].mean()
        if i % 21 == 0 or beta is None:                       # refit monthly on the pool
            pct = rankdata(mood[pos]) / len(pos); beta = logit_fit(pct - 0.5, y); ref = np.sort(mood[pos])
        x = np.searchsorted(ref, mood[t]) / len(ref) - 0.5
        P["logistic on Mood pct"][i] = 1 / (1 + np.exp(-(beta[0] + beta[1] * x)))
    print(f"\n══ +{h}D · Brier skill vs climatology (positive = better than the plain historical share) ══")
    bc = (P["climatology"] - up) ** 2
    for k, p in P.items():
        if k == "climatology": continue
        b = (p - up) ** 2
        def bss(m): return 1 - b[m].mean() / bc[m].mean()
        yy = np.array([bss(ok & (yrs == y)) for y in range(2010, 2027) if (ok & (yrs == y)).sum() > 20])
        print(f"  {k:22s} BSS all {bss(ok):+.3f}  dev {bss(ok & ~hold):+.3f}  hold {bss(ok & hold):+.3f}  · better than climatology in {int((yy > 0).sum())}/{len(yy)} years")
    for k in ("Mood-nearest k=100", "logistic on Mood pct"):
        p = P[k]; print(f"  calibration, {k}:  stated → realised (days)")
        for a, bnd in ((0, .5), (.5, .6), (.6, .7), (.7, .8), (.8, 1.01)):
            m = ok & (p >= a) & (p < bnd)
            if m.sum() > 30: print(f"      {int(100*a):3d}–{min(100, int(100*bnd)):3d}%  stated {100*p[m].mean():5.1f}% → realised {100*up[m].mean():5.1f}%  ({m.sum()})")
