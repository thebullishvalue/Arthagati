import sys; sys.path.insert(0, "../basket")
from common import *
A = load_app()
from core import anumaan
d = pickle.load(open("../basket/pre.pkl", "rb")); raw = d["raw"]; n = len(raw); W0 = 252; HS = n - int(round(n * 0.25))
F = {h: fwd(raw.NIFTY.to_numpy(float), h) for h in H_ALL}
V = pickle.load(open("display.pkl", "rb"))
keys = ["app today (Measured, OU)", "hl1260 probit×30 spliced", "exp probit×30 spliced"]
# 1. Deciles of the score (full history after warm-up): mean forward 250D and 60D return.
print("mean forward return by score decile (1 = most bearish ... 10 = most bullish), full history")
for k in keys:
    s = V[k][W0:]; dec = pd.qcut(pd.Series(s).rank(method="first"), 10, labels=False)
    for h in (60, 250):
        f = F[h][W0:]; m = [np.nanmean(f[dec == j]) * 100 for j in range(10)]
        mono = sum(m[j + 1] > m[j] for j in range(9))
        print(f"  {k:26s} {h:3d}D: " + " ".join(f"{x:+5.1f}" for x in m) + f"   steps up {mono}/9")
# 2. Character: daily change, persistence, band changes per year, one-year lag-1 autocorr.
print("\ncharacter of the score")
for k in keys:
    s = V[k][W0:]; dd = np.diff(s); c = np.select([s < -45, s < -20, s <= 20, s <= 45], [0, 1, 2, 3], 4)
    print(f"  {k:26s} daily |change| median {np.median(np.abs(dd)):.2f} · p95 {np.percentile(np.abs(dd), 95):.1f} · band changes/yr {np.sum(np.diff(c) != 0) / (len(s) / 252):.1f} · 20D autocorr {np.corrcoef(s[:-20], s[20:])[0, 1]:.3f}")
# 3. Downstream: WaveTrend signals and Anumaan calibration on each score.
print("\ndownstream")
for k in keys:
    df = pd.DataFrame({"DATE": raw.DATE, "Mood_Score": V[k], "NIFTY": raw.NIFTY})
    import config as C
    from ui.signals import wt_crossovers
    w = A._calculate_wavetrend_impl(df, "Mood_Score", n1=C.WT_CHANNEL_LEN, n2=C.WT_AVERAGE_LEN, signal_len=C.WT_SIGNAL_LEN)
    g, r = wt_crossovers(w.wt1.to_numpy(float), w.wt2.to_numpy(float))
    g, r = g[g >= W0], r[r >= W0]
    nsig = f"{len(g)} bull / {len(r)} bear; 60D after bull {100*np.nanmean(F[60][g]):+.1f}%, after bear {100*np.nanmean(F[60][r]):+.1f}% (all days {100*np.nanmean(F[60][W0:]):+.1f}%)"
    an = anumaan.run(V[k].astype(float)); rec = anumaan.record(an)
    print(f"  {k:26s} WaveTrend signals {nsig} · Anumaan cone held {rec['cover']:.1%} (target 80%), touches {rec['touch_lo']:.1%}/{rec['touch_hi']:.1%} (target 20%)")
