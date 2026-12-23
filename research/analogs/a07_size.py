"""Size of the move: out-of-sample R² against the historical average (Campbell-Thompson), and the realised forward
return by Mood tercile (terciles set on the pool known that day). Plus what the card's 'Similarity %' measures."""
from acommon import *
from common import load_app
A = load_app()
full = load(); N = len(full); nifty = full.NIFTY.to_numpy(float); mood = full.Mood_Score.to_numpy(float)
W = pickle.load(open("walk.pkl", "rb")); ts = W["ts"]; W0 = int(full.Is_Warmup.to_numpy().sum())
yrs = full.DATE.dt.year.to_numpy()[ts]; hold = full.DATE.to_numpy()[ts] >= np.datetime64(HS_DATE)
for h in (20, 60, 90):
    FWh = fwd(nifty, h); re = FWh[ts]; ok = np.isfinite(re)
    F = {k: np.full(len(ts), np.nan) for k in ("history's average", "app analogs k=10 (mean)", "Mood-nearest k=100", "linear on Mood pct")}
    F["app analogs k=10 (mean)"] = np.array([np.mean(FWh[c]) for c in W["app"]])
    terc = np.full(len(ts), -1); b = None
    for i, t in enumerate(ts):
        pos = np.arange(W0, t + 1 - TAIL); y = FWh[pos]; F["history's average"][i] = y.mean()
        o = np.argsort(np.abs(mood[pos] - mood[t]), kind="stable"); c = []
        for j in o:
            p = pos[j]
            for q in c:
                if abs(p - q) < SEP: break
            else:
                c.append(p)
                if len(c) >= 100: break
        F["Mood-nearest k=100"][i] = np.mean(FWh[np.array(c)])
        if i % 21 == 0 or b is None:
            ref = np.sort(mood[pos]); pct = np.searchsorted(ref, mood[pos]) / len(ref); b = np.polyfit(pct, y, 1)
            q1, q2 = np.quantile(mood[pos], [1 / 3, 2 / 3])
        F["linear on Mood pct"][i] = np.polyval(b, np.searchsorted(ref, mood[t]) / len(ref))
        terc[i] = 0 if mood[t] < q1 else 1 if mood[t] < q2 else 2
    print(f"\n══ +{h}D ══  out-of-sample R² vs the historical average (positive = smaller squared error)")
    e0 = (F["history's average"] - re) ** 2
    for k, f in F.items():
        if k == "history's average": continue
        e = (f - re) ** 2
        r2 = lambda m: 1 - e[m].sum() / e0[m].sum()
        yy = np.array([r2(ok & (yrs == y)) for y in range(2010, 2027) if (ok & (yrs == y)).sum() > 20])
        print(f"  {k:24s} R²os all {100*r2(ok):+6.1f}%  dev {100*r2(ok & ~hold):+6.1f}%  hold {100*r2(ok & hold):+6.1f}%  · better in {int((yy > 0).sum())}/{len(yy)} years")
    print("  realised mean forward return by Mood tercile (set on the pool that day):")
    for lab, m0 in (("all", ok), ("dev", ok & ~hold), ("holdout", ok & hold)):
        cells = [f"{['expensive', 'middle', 'cheap'][g]} {re[m0 & (terc == g)].mean():+5.2f}% ({(m0 & (terc == g)).sum()})" for g in (0, 1, 2)]
        print(f"     {lab:8s} " + " · ".join(cells) + f" · overall {re[m0].mean():+5.2f}%")
# What 'Similarity %' measures: the composite of the top 10 on a sample of days, and how close they really are
F5 = app_features(full); days = full.DATE.values.astype("datetime64[D]").astype(float)
cand, cur = detrended_windows(mood); sims, dm_app, dm_near = [], [], []
for i in range(0, len(ts), 20):
    t = ts[i]; ch, sc = match(t, F5, None, W0, days, cand, cur, A)
    pos = np.arange(W0, t + 1 - min(TAIL, t + 1 - 5)); sims += list(sc[np.searchsorted(pos, ch)])
    dm_app.append(np.median(np.abs(mood[ch] - mood[t]))); dm_near.append(np.median(np.abs(mood[W["mood_near"][i]] - mood[t])))
sims = np.array(sims) * 100
print(f"\nCard 'Similarity %' over {len(dm_app)} sampled days: median {np.median(sims):.0f}%, 10th pct {np.percentile(sims, 10):.0f}%, 90th {np.percentile(sims, 90):.0f}%")
print(f"Median |Mood gap| to today: app analogs {np.median(dm_app):.1f} pts · 10 Mood-nearest {np.median(dm_near):.1f} pts · Mood's own daily-sd across history {np.std(mood[W0:]):.1f}")
