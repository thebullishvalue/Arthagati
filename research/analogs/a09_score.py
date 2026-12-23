import sys
from acommon import *
full = load(); dates = full.DATE.to_numpy()
R = pickle.load(open(sys.argv[1], "rb"))
def skill(a, b):  # 1 - loss/loss_clim
    return 1 - np.nanmean(a) / np.nanmean(b)
for h, D in R.items():
    tt, y, M = D["tt"], D["y"], D["M"]; yrs = pd.DatetimeIndex(dates[tt]).year.to_numpy(); hold = dates[tt] >= np.datetime64(HS_DATE)
    C = M["climatology"]; up = (y > 0).astype(float)
    print(f"\n══ +{h}D ══ days {len(tt)} · climatology coverage of its 80% range {100*np.nanmean(C['cov']):.1f}%")
    print(f"{'':26s} {'IC':>6s} {'R²os':>7s} {'Brier':>7s} {'CRPS':>7s} {'Range':>7s} {'cover':>6s} | CRPS skill dev / hold · yrs+ · t | Range skill yrs+")
    for d, m in M.items():
        if d == "climatology": continue
        ok = np.isfinite(m["mean"]) & np.isfinite(C["mean"])
        se = (m["mean"] - y) ** 2; sc = (C["mean"] - y) ** 2
        bs = (m["pup"] - up) ** 2; bc = (C["pup"] - up) ** 2
        r = lambda a, b, msk: 1 - a[msk].mean() / b[msk].mean()
        yy = np.array([r(m["crps"], C["crps"], ok & (yrs == Y)) for Y in np.unique(yrs) if (ok & (yrs == Y)).sum() > 30])
        yi = np.array([r(m["is"], C["is"], ok & (yrs == Y)) for Y in np.unique(yrs) if (ok & (yrs == Y)).sum() > 30])
        tst = yy.mean() / (yy.std(ddof=1) / np.sqrt(len(yy)))
        print(f"{d:26s} {spearman(m['mean'][ok], y[ok]):+6.3f} {100*r(se, sc, ok):+6.1f}% {r(bs, bc, ok):+7.3f} {r(m['crps'], C['crps'], ok):+7.3f} "
              f"{r(m['is'], C['is'], ok):+7.3f} {100*np.nanmean(m['cov'][ok]):5.1f}% | {r(m['crps'], C['crps'], ok & ~hold):+.3f} / {r(m['crps'], C['crps'], ok & hold):+.3f} · "
              f"{int((yy > 0).sum()):2d}/{len(yy)} · {tst:+.2f} | {int((yi > 0).sum()):2d}/{len(yi)}")
