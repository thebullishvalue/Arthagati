"""Regime precedent, walk-forward. On every day t the forecast is the EMPIRICAL DISTRIBUTION of forward returns of the
past days in the same regime as t, restricted to days whose h-day outcome was already known on t (p + h <= t).
Scored against climatology (every past day with a known outcome) with proper scores:
  mean  : IC and out-of-sample R² (squared error)        P(up): Brier skill
  80% range (10th-90th pct): coverage and interval-score skill   whole distribution: CRPS skill
Regime definitions (all causal): fixed Mood bands (the app's), quantiles of the Mood known on t, PE terciles (raw,
spliced), and the 100 nearest past days by Mood (20 days apart)."""
import sys, time
from acommon import *
full = load(); N = len(full); nifty = full.NIFTY.to_numpy(float); mood = full.Mood_Score.to_numpy(float)
pe = pd.read_pickle("pe.pkl").NIFTY50_PE.to_numpy(float); dates = full.DATE.to_numpy()
brk = int(np.searchsorted(dates, np.datetime64("2021-03-31"))); f = (nifty[brk - 1] / pe[brk - 1]) / (nifty[brk] / pe[brk])
pe_sp = pe.copy(); pe_sp[:brk] *= f                      # applied only on days t >= brk (before it, ranks are unchanged)
W0 = int(full.Is_Warmup.to_numpy().sum()); T0 = W0 + 504 + TAIL
HZ = (20, 60, 125, 250); FW = {h: fwd(nifty, h) for h in HZ}
STEP = int(sys.argv[1]) if len(sys.argv) > 1 else 1
ts = np.arange(T0, N, STEP)
def band5(m): return np.digitize(m, [-45, -20, 20, 45])          # 0 V.Bear(expensive) .. 4 V.Bull(cheap)
def band3(m): return np.digitize(m, [-20, 20])
DEFS = ["Mood bands ±20/±45 (5)", "Mood bands ±20 (3)", "Mood terciles", "Mood quintiles", "PE terciles (raw)",
        "PE terciles (spliced)", "Mood 100-nearest"]
def crps(v, y):
    v = np.sort(v); m = len(v); i = np.arange(1, m + 1)
    return np.mean(np.abs(v - y)) - np.sum((2 * i - m - 1) * v) / m ** 2
def iscore(v, y, a=0.2):
    l, u = np.quantile(v, [a / 2, 1 - a / 2]); return (u - l) + 2 / a * ((l - y) * (y < l) + (y - u) * (y > u)), (l <= y <= u)
def regime_sets(t, h):
    pos = np.arange(W0, t - h + 1)                                  # outcome known on t
    known = mood[W0:t + 1]; out = {}
    out[DEFS[0]] = pos[band5(mood[pos]) == band5(mood[t])]
    out[DEFS[1]] = pos[band3(mood[pos]) == band3(mood[t])]
    for name, q in ((DEFS[2], 3), (DEFS[3], 5)):
        e = np.quantile(known, np.linspace(0, 1, q + 1)[1:-1]); out[name] = pos[np.digitize(mood[pos], e) == np.digitize(mood[t], e)]
    for name, x in ((DEFS[4], pe), (DEFS[5], pe_sp if t >= brk else pe)):
        e = np.quantile(x[W0:t + 1], [1 / 3, 2 / 3]); out[name] = pos[np.digitize(x[pos], e) == np.digitize(x[t], e)]
    o = pos[np.argsort(np.abs(mood[pos] - mood[t]), kind="stable")]; c = []
    for p in o:
        if all(abs(p - q) >= SEP for q in c):
            c.append(p)
            if len(c) >= 100: break
    out[DEFS[6]] = np.array(c)
    return pos, out
t0 = time.time(); R = {}
for h in HZ:
    tt = ts[ts + h < N]; M = {d: {k: np.full(len(tt), np.nan) for k in ("mean", "pup", "crps", "is", "cov", "n")} for d in DEFS + ["climatology"]}
    y = FW[h][tt]
    for i, t in enumerate(tt):
        pos, sets = regime_sets(t, h); sets["climatology"] = pos
        for d, s in sets.items():
            if len(s) < 20: continue
            v = FW[h][s]; M[d]["mean"][i] = v.mean(); M[d]["pup"][i] = (v > 0).mean(); M[d]["crps"][i] = crps(v, y[i])
            M[d]["is"][i], M[d]["cov"][i] = iscore(v, y[i]); M[d]["n"][i] = len(s)
    R[h] = dict(tt=tt, y=y, M=M)
    print(f"+{h}D done {time.time() - t0:.0f}s", flush=True)
pickle.dump(R, open(f"regime_step{STEP}.pkl", "wb"))
