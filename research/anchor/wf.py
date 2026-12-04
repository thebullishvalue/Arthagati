import sys; sys.path.insert(0, "../basket")
from common import *
d = pickle.load(open("../basket/pre.pkl", "rb")); raw = d["raw"]; n = len(raw); W0 = 252
F = {h: fwd(raw.NIFTY.to_numpy(float), h) for h in H_ALL}
S = pickle.load(open("grid_sig.pkl", "rb"))
cur = S[("no", 252, "ou")]
dates = raw.DATE.values
rows = []
for T in ["2010-01-01", "2012-01-01", "2014-01-01", "2016-01-01", "2018-01-01", "2020-01-01", "2022-01-01", "2024-01-01"]:
    t = int(np.searchsorted(dates, np.datetime64(T))); dev_end = t - 250; tst = (t, min(t + 504, n))
    # Choose among every variant using past data only (splice variants only once the break is in the past).
    cands = {k: s for k, s in S.items() if (k[0] == "no" or T >= "2021-04-01")}
    pick = max(cands, key=lambda k: score(cands[k], F, W0, dev_end)[0])
    r = lambda s: score(s, F, tst[0], tst[1], (20, 60, 125), nb=4)[0]
    rows.append(dict(origin=T[:4], picked=f"hl {pick[1] if pick[1] < 10**6 else 'exp'}, {pick[2]}" + (", spliced" if pick[0] == "yes" else ""),
                     test_picked=round(r(S[pick]), 3), test_current=round(r(cur), 3),
                     test_1260_fixed=round(r(S[("no", 1260, "fixed")]), 3), test_exp_fixed=round(r(S[("no", 10**7, "fixed")]), 3)))
T_ = pd.DataFrame(rows); pd.set_option("display.width", 200); print(T_.to_string(index=False))
for c in ("test_picked", "test_1260_fixed", "test_exp_fixed"):
    g = T_[c] - T_.test_current; print(f"{c:16s} minus current: mean {g.mean():+.3f}, better in {(g > 0).sum()}/{len(g)}")
