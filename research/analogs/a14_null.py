"""Is the band spread distinguishable from chance? Spread = mean forward return of Bullish-side days minus Bearish-side
days (and Bullish minus all, and all minus Bearish). Null: the band series circularly shifted within the window, as
validation.py does for the score (keeps band persistence and the returns' own autocorrelation). Also: the order as
it would have been read at each year-end from the outcomes known then."""
from acommon import *
P = pickle.load(open("profiles.pkl", "rb")); HZ = (20, 60, 125, 250); rng = np.random.default_rng(7)
for prof in ("measured", "rates", "broad", "valuation", "breadth"):
    f = P[prof].reset_index(drop=True); N = len(f); nifty = f.NIFTY.to_numpy(float); mood = f.Mood_Score.to_numpy(float)
    W0 = int(f.Is_Warmup.sum()); hs = N - int(round(N * 0.25)); b = np.digitize(mood, [-20, 20]).astype(float); b[:W0] = np.nan
    print(f"\n{prof}: holdout from {str(f.DATE[hs])[:10]}")
    for name, (a, z) in (("dev", (W0, hs)), ("holdout", (hs, N)), ("all", (W0, N))):
        cells = []
        for h in HZ:
            R = fwd(nifty, h)[a:z]; bb = b[a:z]; ok = np.isfinite(R); R, bb = R[ok], bb[ok]; m = len(R)
            def spread(lab):
                u, d = lab == 2, lab == 0
                return R[u].mean() - R[d].mean() if u.sum() >= 20 and d.sum() >= 20 else np.nan
            s0 = spread(bb)
            if not np.isfinite(s0): cells.append(f"+{h}D —"); continue
            sh = rng.integers(h, m - h, 500); null = np.array([spread(np.roll(bb, k)) for k in sh]); null = null[np.isfinite(null)]
            p = (1 + (null >= s0).sum()) / (1 + len(null)); iw = m / h
            cells.append(f"+{h}D {s0:+6.1f}pp p {p:.3f} ({iw:4.1f} win)")
        print(f"   {name:8s} " + " | ".join(cells))
    # order as read at each year-end
    yrs = pd.DatetimeIndex(f.DATE).year.to_numpy(); held = {h: [] for h in HZ}
    for Y in range(2010, 2026):
        t = np.where(yrs == Y)[0][-1]
        for h in HZ:
            R = fwd(nifty, h); pos = np.arange(W0, t - h + 1); mu = [R[pos][b[pos] == k].mean() if (b[pos] == k).sum() >= 20 else np.nan for k in (0, 1, 2)]
            held[h].append(bool(mu[0] < mu[1] < mu[2]) if np.all(np.isfinite(mu)) else None)
    print("   order Bearish<Neutral<Bullish in the outcomes known at each year-end 2010–2025: " +
          " · ".join(f"+{h}D {sum(1 for x in v if x)}/{sum(1 for x in v if x is not None)}" for h, v in held.items()))
