"""Band ordering on every predictor profile, dev (before 2021-10-26) and holdout. A cell is 'ordered' when the band
means rise Bearish < Neutral < Bullish (3-way) or rise across all five (5-way, empty bands skipped)."""
from acommon import *
P = pickle.load(open("profiles.pkl", "rb")); HZ = (20, 60, 125, 250)
def fwd_dd(nifty, h):
    N = len(nifty); o = np.full(N, np.nan)
    from numpy.lib.stride_tricks import sliding_window_view as sw
    m = sw(nifty[1:], h).min(1); o[:len(m)] = (m / nifty[:len(m)] - 1) * 100; return o
print(f"{'profile':12s} {'split':5s} " + " ".join(f"{'+'+str(h)+'D mean B/N/U':>24s}" for h in HZ) + "   ordered (mean · share+ · worst fall)")
summary = {}
for prof, f in P.items():
    f = f.reset_index(drop=True); N = len(f); nifty = f.NIFTY.to_numpy(float); mood = f.Mood_Score.to_numpy(float)
    W0 = int(f.Is_Warmup.sum()); hi = int(np.searchsorted(f.DATE.to_numpy(), np.datetime64(HS_DATE)))
    b3 = np.digitize(mood, [-20, 20]); b5 = np.digitize(mood, [-45, -20, 20, 45]); idx = np.arange(N)
    share = [100 * np.mean(b3[W0:] == k) for k in range(3)]
    for part, m0 in (("dev", (idx >= W0) & (idx < hi)), ("hold", idx >= hi)):
        cells, ordm, ords, ordd, ord5 = [], 0, 0, 0, 0
        for h in HZ:
            R = fwd(nifty, h); D = fwd_dd(nifty, h); ok = m0 & np.isfinite(R)
            mu = [R[ok & (b3 == k)].mean() if (ok & (b3 == k)).sum() >= 20 else np.nan for k in range(3)]
            sp = [(R[ok & (b3 == k)] > 0).mean() if (ok & (b3 == k)).sum() >= 20 else np.nan for k in range(3)]
            dd = [D[ok & (b3 == k)].mean() if (ok & (b3 == k)).sum() >= 20 else np.nan for k in range(3)]
            m5 = [R[ok & (b5 == k)].mean() for k in range(5) if (ok & (b5 == k)).sum() >= 20]
            ordm += bool(mu[0] < mu[1] < mu[2]); ords += bool(sp[0] < sp[1] < sp[2]); ordd += bool(dd[0] < dd[1] < dd[2])
            ord5 += bool(np.all(np.diff(m5) > 0))
            cells.append("/".join(f"{x:+.1f}" if np.isfinite(x) else "—" for x in mu))
        summary[(prof, part)] = (ordm, ords, ordd, ord5)
        print(f"{prof:12s} {part:5s} " + " ".join(f"{c:>24s}" for c in cells) + f"   {ordm}/4 · {ords}/4 · {ordd}/4 | 5-way {ord5}/4"
              + (f"   shares B/N/U {share[0]:.0f}/{share[1]:.0f}/{share[2]:.0f}%" if part == "dev" else ""))
