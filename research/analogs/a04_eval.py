from acommon import *
full = load(); N = len(full); nifty = full.NIFTY.to_numpy(float); mood = full.Mood_Score.to_numpy(float)
W = pickle.load(open("walk.pkl", "rb")); ts = W["ts"]
yrs = full.DATE.dt.year.to_numpy()[ts]; hold = (full.DATE.to_numpy()[ts] >= np.datetime64(HS_DATE))
HZ = (5, 20, 60, 90)
def stats(fc, re, label):
    ok = np.isfinite(fc) & np.isfinite(re)
    ic, icd, ich = spearman(fc[ok], re[ok]), spearman(fc[ok & ~hold], re[ok & ~hold]), spearman(fc[ok & hold], re[ok & hold])
    yy = np.array([spearman(fc[ok & (yrs == y)], re[ok & (yrs == y)]) for y in range(2010, 2027)]); yy = yy[np.isfinite(yy)]
    tt = yy.mean() / (yy.std(ddof=1) / np.sqrt(len(yy)))
    return f"{label:22s} IC {ic:+.3f} | dev {icd:+.3f} hold {ich:+.3f} | years + {int((yy > 0).sum())}/{len(yy)}  t {tt:+.2f}"
for h in HZ:
    FWh = fwd(nifty, h); re = FWh[ts]
    app = np.array([np.median(FWh[c]) for c in W["app"]]); hit = np.array([np.mean(FWh[c] > 0) for c in W["app"]])
    lo = np.array([np.min(FWh[c]) for c in W["app"]]); hi = np.array([np.max(FWh[c]) for c in W["app"]])
    mn = np.array([np.median(FWh[c]) for c in W["mood_near"]])
    R = np.array([[np.median(FWh[c]) for c in r] for r in W["rand"]])          # days x 20
    ok = np.isfinite(re)
    print(f"\n══ +{h}D · {ok.sum()} days with a realised outcome ══")
    print(stats(app, re, "App analogs (median)"))
    print(stats(mn, re, "Mood-nearest analogs"))
    print(stats(mood[ts], re, "Mood Score itself"))
    nulls = np.array([spearman(R[ok, r], re[ok]) for r in range(R.shape[1])])
    print(f"{'Random analogs':22s} IC over 20 draws: mean {nulls.mean():+.3f}, range {nulls.min():+.3f} … {nulls.max():+.3f}")
    # does what it shows happen?  stated hit rate vs realised share positive
    print("  stated '% positive'  →  realised share positive  (days)")
    for a, b in ((0, .3), (.3, .5), (.5, .7), (.7, .9), (.9, 1.01)):
        m = ok & (hit >= a) & (hit < b)
        if m.sum(): print(f"    {int(a*100):3d}–{min(int(b*100),100):3d}%  stated mean {100*hit[m].mean():5.1f}%  →  realised {100*(re[m] > 0).mean():5.1f}%   ({m.sum()})")
    print(f"    unconditional share positive on these days: {100*(re[ok] > 0).mean():.1f}%")
    cov = ok & (re >= lo) & (re <= hi)
    print(f"  realised inside the analogs' worst…best range: {100*cov.sum()/ok.sum():.1f}%  (10 exchangeable draws would give 81.8%)")
    pos, neg = ok & (app > 0), ok & (app <= 0)
    print(f"  median forecast > 0 on {100*pos.sum()/ok.sum():.0f}% of days: realised mean {re[pos].mean():+.2f}%, positive {100*(re[pos]>0).mean():.0f}%"
          f" | ≤ 0: realised mean {re[neg].mean():+.2f}%, positive {100*(re[neg]>0).mean():.0f}%")
    # error against the plain historical average known on that day (rows whose window had closed)
    cs = np.nancumsum(np.nan_to_num(FWh)); cnt = np.cumsum(np.isfinite(FWh))
    base = np.array([cs[t - h] / max(cnt[t - h], 1) for t in ts])
    am = np.array([np.mean(FWh[c]) for c in W["app"]])
    print(f"  mean abs error: analog mean {np.mean(np.abs(am[ok]-re[ok])):.2f} · analog median {np.mean(np.abs(app[ok]-re[ok])):.2f} · history's average {np.mean(np.abs(base[ok]-re[ok])):.2f} (pts)")
