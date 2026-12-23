"""Walk-forward: on every row t, the analogs the app would have shown, saved with their forecasts.
Also two reference matchers on the same days: 10 random separated dates, and the 10 nearest by Mood Score alone."""
import time
from acommon import *
from common import load_app
A = load_app()
full = load(); N = len(full); F = app_features(full); days = full.DATE.values.astype("datetime64[D]").astype(float)
cand, cur = detrended_windows(full.Mood_Score.to_numpy(float))
W0 = int(full.Is_Warmup.to_numpy().sum()); T0 = W0 + 504 + TAIL
nifty = full.NIFTY.to_numpy(float); HZ = (5, 20, 60, 90); FW = {h: fwd(nifty, h) for h in HZ}
ts = np.arange(T0, N)
rng = np.random.default_rng(7)
out = dict(ts=ts, app=[], score_top=[], mood_near=[], rand=[])
t0 = time.time()
mood = full.Mood_Score.to_numpy(float)
for t in ts:
    ch, sc = match(t, F, None, W0, days, cand, cur, A)
    out["app"].append(ch)
    pos = np.arange(W0, t + 1 - min(TAIL, t + 1 - 5)); 
    out["score_top"].append(np.sort(sc)[::-1][:1] if sc is not None else [np.nan])
    # nearest by Mood alone, same separation
    o = np.argsort(np.abs(mood[pos] - mood[t]), kind="stable"); c = []
    for j in o:
        p = pos[j]
        if all(abs(p - q) >= SEP for q in c):
            c.append(p)
            if len(c) >= K: break
    out["mood_near"].append(np.array(c))
    # 20 random draws of 10 separated dates (the null), kept as arrays
    R = []
    for r in range(20):
        o = rng.permutation(len(pos)); c = []
        for j in o:
            p = pos[j]
            if all(abs(p - q) >= SEP for q in c):
                c.append(p)
                if len(c) >= K: break
        R.append(c)
    out["rand"].append(np.array(R))
print(f"{len(ts)} days in {time.time() - t0:.0f}s; first {full.DATE.iloc[T0].date()}, last {full.DATE.iloc[-1].date()}")
pickle.dump(out, open("walk.pkl", "wb"))
