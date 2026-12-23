"""What would give analogs an edge? Feature sets x number of analogs, z-scored distance on the candidate pool the app
uses (rows up to t-90, after warm-up), the app's 20-day separation, forecast = mean forward return of the analogs.
Every 5th day from 2009-11-13. Bars: the Mood Score's own rank, and a Mood-decile base rate."""
import time
from acommon import *
full = load(); N = len(full); nifty = full.NIFTY.to_numpy(float); mood = full.Mood_Score.to_numpy(float)
s = pd.Series(nifty); lr = np.log(s).diff()
X = {
    "mood": mood,
    "moodvol": full.Mood_Volatility.to_numpy(float),
    "roc14": s.pct_change(14).fillna(0).to_numpy(),
    "hurst": full.Hurst.to_numpy(float), "entropy": full.Market_Entropy.to_numpy(float),
    "dist200": (s / s.rolling(200).mean() - 1).to_numpy(),
    "mom250": s.pct_change(250).to_numpy(),
    "dd250": (s / s.rolling(250).max() - 1).to_numpy(),
    "vol20": (lr.rolling(20).std() * np.sqrt(252)).to_numpy(),
}
SETS = {
    "app features (z, equal)": ["mood", "moodvol", "roc14", "hurst", "entropy"],
    "Mood only": ["mood"],
    "Mood + trend (vs 200DMA)": ["mood", "dist200"],
    "Mood + 1Y momentum": ["mood", "mom250"],
    "Mood + drawdown": ["mood", "dd250"],
    "Mood + realised vol": ["mood", "vol20"],
    "Mood + 14D change": ["mood", "roc14"],
    "Mood + trend + vol": ["mood", "dist200", "vol20"],
    "price state only": ["dist200", "mom250", "vol20"],
}
KS = (10, 30, 100)
W0 = int(full.Is_Warmup.to_numpy().sum()); T0 = W0 + 504 + TAIL
ts = np.arange(T0, N, 5)
HZ = (20, 60, 90); FW = {h: fwd(nifty, h) for h in HZ}
yrs = full.DATE.dt.year.to_numpy()[ts]; hold = full.DATE.to_numpy()[ts] >= np.datetime64(HS_DATE)
def pick(order, pos, k):
    chosen = []
    for j in order:
        p = pos[j]
        for c in chosen:
            if abs(p - c) < SEP: break
        else:
            chosen.append(p)
            if len(chosen) >= k: break
    return chosen
t0 = time.time(); fc = {}
for name, cols in SETS.items():
    M = np.column_stack([X[c] for c in cols])
    for k in KS: fc[(name, k)] = {h: np.full(len(ts), np.nan) for h in HZ}
    for i, t in enumerate(ts):
        pos = np.arange(max(W0, 250), t + 1 - TAIL); P = M[pos]; okr = np.isfinite(P).all(1); pos, P = pos[okr], P[okr]
        if not np.isfinite(M[t]).all() or len(pos) < 200: continue
        mu, sd = P.mean(0), P.std(0); sd[sd == 0] = 1
        d = (((P - mu) / sd - (M[t] - mu) / sd) ** 2).sum(1); order = np.argsort(d, kind="stable")
        ch = pick(order, pos, max(KS))
        for k in KS:
            c = np.array(ch[:k])
            for h in HZ: fc[(name, k)][h][i] = np.nanmean(FW[h][c])
# Mood decile base rate (all pool days in today's decile), and the Mood Score's own rank
dec = {h: np.full(len(ts), np.nan) for h in HZ}
for i, t in enumerate(ts):
    pos = np.arange(W0, t + 1 - TAIL); q = np.quantile(mood[pos], np.linspace(0, 1, 11)); b = np.clip(np.searchsorted(q, mood[t], side="right") - 1, 0, 9)
    inb = pos[(mood[pos] >= q[b]) & (mood[pos] <= q[b + 1])]
    for h in HZ: dec[h][i] = np.nanmean(FW[h][inb])
print(f"grid built in {time.time() - t0:.0f}s on {len(ts)} days")
pickle.dump(dict(fc=fc, dec=dec, ts=ts), open("grid.pkl", "wb"))
def row(f, re, ref=None):
    ok = np.isfinite(f) & np.isfinite(re)
    yy = np.array([spearman(f[ok & (yrs == y)], re[ok & (yrs == y)]) for y in range(2010, 2027)])
    out = f"IC {spearman(f[ok], re[ok]):+.3f}  dev {spearman(f[ok & ~hold], re[ok & ~hold]):+.3f}  hold {spearman(f[ok & hold], re[ok & hold]):+.3f}  yrs+ {int(np.nansum(yy > 0)):2d}/{int(np.isfinite(yy).sum())}"
    if ref is not None:
        dd = yy - ref; dd = dd[np.isfinite(dd)]
        out += f"  vs Mood: better {int((dd > 0).sum()):2d}/{len(dd)} t {dd.mean() / (dd.std(ddof=1) / np.sqrt(len(dd))):+.2f}"
    return out, yy
for h in HZ:
    re = FW[h][ts]
    print(f"\n══ +{h}D ══")
    s_m, ym = row(mood[ts], re); print(f"{'Mood Score itself (rank)':34s}      {s_m}")
    print(f"{'Mood decile base rate':34s}      {row(dec[h], re, ym)[0]}")
    for name in SETS:
        for k in KS:
            print(f"{name:34s} k={k:<3d} {row(fc[(name, k)][h], re, ym)[0]}")
