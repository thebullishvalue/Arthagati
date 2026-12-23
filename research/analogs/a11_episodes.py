"""Episodes, risk and order. Regime = the app's own Mood bands (3-way at ±20; 5-way at ±20/±45 for counts).
An EPISODE is a run of days in one band; a run broken for fewer than 20 sessions continues the same episode."""
from acommon import *
full = load(); N = len(full); nifty = full.NIFTY.to_numpy(float); mood = full.Mood_Score.to_numpy(float); dates = full.DATE.to_numpy()
W0 = int(full.Is_Warmup.to_numpy().sum()); hold_i = int(np.searchsorted(dates, np.datetime64(HS_DATE)))
b3 = np.digitize(mood, [-20, 20]); b5 = np.digitize(mood, [-45, -20, 20, 45]); NAMES3 = ["Bearish", "Neutral", "Bullish"]
NAMES5 = ["V.Bearish", "Bearish", "Neutral", "Bullish", "V.Bullish"]
def episodes(lab, k, gap=20, start=W0):
    idx = np.where(lab[start:] == k)[0] + start; eps = []
    for i in idx:
        if eps and i - eps[-1][1] <= gap: eps[-1][1] = i
        else: eps.append([i, i])
    return eps
print("Episodes per band (gap-merge 20 sessions), whole history after warm-up / before holdout / in holdout")
for lab, names in ((b5, NAMES5), (b3, NAMES3)):
    for k, nm in enumerate(names):
        e = episodes(lab, k); d = (lab[W0:] == k).sum()
        print(f"  {nm:10s} days {d:5d} ({100*d/(N-W0):4.1f}%) episodes {len(e):3d}  dev {sum(1 for a,b in e if a < hold_i):3d}  hold {sum(1 for a,b in e if a >= hold_i):3d}  median length {np.median([b-a+1 for a,b in e]) if e else 0:.0f}")
# forward max drawdown within h sessions, and forward return
def fwd_dd(h):
    o = np.full(N, np.nan)
    for t in range(N - h): o[t] = (nifty[t + 1:t + h + 1].min() / nifty[t] - 1) * 100
    return o
print("\nBy band (3-way), every day after warm-up: mean forward return · share positive · mean worst fall inside the window · P(fall ≥10%)")
for h in (20, 60, 125, 250):
    R = fwd(nifty, h); D = fwd_dd(h); ok = np.isfinite(R) & (np.arange(N) >= W0)
    print(f" +{h}D")
    for part, m0 in (("dev", ok & (np.arange(N) < hold_i)), ("hold", ok & (np.arange(N) >= hold_i)), ("all", ok)):
        cells = []
        for k in range(3):
            m = m0 & (b3 == k)
            cells.append(f"{NAMES3[k]} {R[m].mean():+6.1f}% {100*(R[m]>0).mean():3.0f}%+ dd {D[m].mean():+6.1f} P10 {100*(D[m]<=-10).mean():3.0f}% (n {m.sum()})" if m.sum() else f"{NAMES3[k]} —")
        print(f"   {part:4s} " + " | ".join(cells) + f" | all {R[m0].mean():+.1f}% dd {D[m0].mean():+.1f} P10 {100*(D[m0]<=-10).mean():.0f}%")
# per-episode outcomes, 3-way: mean forward return across the episode's days and from its first day
print("\nPer episode (3-way bands): first day → +60D and +250D, and mean +60D across its days")
for k in range(3):
    e = episodes(b3, k); r60 = fwd(nifty, 60); r250 = fwd(nifty, 250)
    rows = [(str(dates[a])[:10], str(dates[b])[:10], b - a + 1, r60[a], np.nanmean(r60[a:b + 1]), r250[a]) for a, b in e if b - a + 1 >= 5]
    print(f"  {NAMES3[k]}: {len(rows)} episodes of ≥5 days")
    for r in rows: print(f"     {r[0]} → {r[1]} {r[2]:4d}d   entry+60D {r[3]:+6.1f}%  mean+60D {r[4]:+6.1f}%  entry+250D {r[5]:+6.1f}%")
