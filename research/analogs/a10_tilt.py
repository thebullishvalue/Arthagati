"""The ORDERING claim, out of sample. Each day's regime is assigned with only the data known that day; the realised
forward return is compared with the history's average known that day (excess). Questions:
  1. Do expensive / cheap days go on to under / outperform the average, in dev, holdout and year by year?
  2. Is the estimated tilt (regime base rate − all-days base rate, known that day) right in sign more often than not?
  3. What is the tilt worth to an allocator (more invested when cheap), against always invested?"""
import sys
from acommon import *
full = load(); N = len(full); nifty = full.NIFTY.to_numpy(float); mood = full.Mood_Score.to_numpy(float); dates = full.DATE.to_numpy()
pe = pd.read_pickle("pe.pkl").NIFTY50_PE.to_numpy(float)
brk = int(np.searchsorted(dates, np.datetime64("2021-03-31"))); f = (nifty[brk - 1] / pe[brk - 1]) / (nifty[brk] / pe[brk])
pe_sp = pe.copy(); pe_sp[:brk] *= f
W0 = int(full.Is_Warmup.to_numpy().sum()); T0 = W0 + 504 + TAIL; ts = np.arange(T0, N)
yr = pd.DatetimeIndex(dates).year.to_numpy()
# regime of day t, assigned on t: tercile of the value among all values known on t (0 expensive, 1 middle, 2 cheap)
def terc(x, sign):
    out = np.full(N, -1)
    for t in ts:
        e = np.quantile(x[W0:t + 1], [1 / 3, 2 / 3]); g = np.digitize(x[t], e); out[t] = g if sign > 0 else 2 - g
    return out
VARS = {"Mood terciles": terc(mood, +1), "PE terciles (raw)": terc(pe, -1),
        "PE terciles (spliced)": terc(np.where(np.arange(N) >= brk, 0, 0) + pe, -1)}
# spliced: on days t >= brk the history before brk is scaled; recompute properly
sp = np.full(N, -1)
for t in ts:
    x = pe_sp if t >= brk else pe; e = np.quantile(x[W0:t + 1], [1 / 3, 2 / 3]); sp[t] = 2 - np.digitize(x[t], e)
VARS["PE terciles (spliced)"] = sp
VARS["Mood bands ±20 (3)"] = np.where(np.arange(N) >= T0, np.digitize(mood, [-20, 20]), -1)
for h in (20, 60, 125, 250):
    R = fwd(nifty, h); cm = np.full(N, np.nan)
    cs = np.nancumsum(np.where(np.isfinite(R), R, 0)); 
    for t in ts:
        if t - h >= W0: cm[t] = np.nanmean(R[W0:t - h + 1])
    ok = np.isfinite(R) & np.isfinite(cm) & (np.arange(N) >= T0); ex = R - cm
    hold = dates >= np.datetime64(HS_DATE)
    print(f"\n══ +{h}D ══  realised return minus the history's average known that day (pp), by the regime assigned that day")
    print(f"{'':24s} {'expensive':>22s} {'middle':>22s} {'cheap':>22s} | cheap−exp. by year (yrs with both) | exp<0 yrs")
    for v, g in VARS.items():
        cells = []
        for k in (0, 1, 2):
            m = ok & (g == k); cells.append(f"{ex[m & ~hold].mean():+5.1f}/{ex[m & hold].mean() if (m & hold).any() else np.nan:+5.1f} ({m.mean()*100/ok.mean():3.0f}%)")
        sp_y, ex_y = [], []
        for Y in range(2010, 2027):
            a = ok & (yr == Y) & (g == 2); b = ok & (yr == Y) & (g == 0)
            if a.sum() > 20 and b.sum() > 20: sp_y.append(ex[a].mean() - ex[b].mean())
            if b.sum() > 20: ex_y.append(ex[b].mean())
        sp_y = np.array(sp_y); ex_y = np.array(ex_y)
        print(f"{v:24s} " + " ".join(f"{c:>22s}" for c in cells) +
              f" | {int((sp_y > 0).sum())}/{len(sp_y)} mean {sp_y.mean() if len(sp_y) else np.nan:+.1f} | {int((ex_y < 0).sum())}/{len(ex_y)}")
print("\ncells: dev / holdout mean excess, (share of days)")
