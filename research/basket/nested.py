from common import *
d = pickle.load(open("pre.pkl", "rb")); P, E, raw = d["P"], d["E"], d["raw"]
n = P["n"]; W0 = P["min_warmup"]
nifty = raw["NIFTY"].to_numpy(float); F = {h: fwd(nifty, h) for h in H_ALL}
anchor = mood(P, [], mode="anchor"); broad = mood(P, list(E))
negpe = -raw["NIFTY50_PE"].to_numpy(float); negpe[:W0] = np.nan
dates = raw["DATE"]
def idx(s): return int(np.searchsorted(dates.values, np.datetime64(s)))
cache = {}
def m(vs):
    k = tuple(sorted(vs))
    if k not in cache: cache[k] = mood(P, list(k)) if k else anchor
    return cache[k]
out = []
for T in ["2012-01-01", "2014-01-01", "2016-01-01", "2018-01-01", "2020-01-01", "2022-01-01", "2024-01-01"]:
    t = idx(T); dev_end = t - 250                       # embargo: no forward return crosses T
    tst = (t, min(t + 504, n))
    chosen, best = [], score(anchor, F, W0, dev_end)[0]
    while len(chosen) < 6:
        cand = [(score(m(chosen + [v]), F, W0, dev_end)[0], v) for v in E if v not in chosen]
        s, v = max(cand)
        if s < best + 0.005: break
        chosen.append(v); best = s
    sel = m(chosen)
    r = lambda sig: score(sig, F, tst[0], tst[1], (20, 60, 125), nb=4)[0]
    out.append(dict(origin=T[:4], chosen=", ".join(chosen) or "(none)", dev_gain=round(best - score(anchor, F, W0, dev_end)[0], 3),
                    test_sel=round(r(sel), 3), test_anchor=round(r(anchor), 3), test_broad=round(r(broad), 3), test_negPE=round(r(negpe), 3)))
T_ = pd.DataFrame(out); pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 80)
print(T_.to_string(index=False))
g = T_.test_sel - T_.test_anchor
print(f"\nselected minus anchor-only on the unseen 2 years: mean {g.mean():+.3f}, better in {(g > 0).sum()}/{len(g)}")
g2 = T_.test_sel - T_.test_broad
print(f"selected minus broad: mean {g2.mean():+.3f}, better in {(g2 > 0).sum()}/{len(g2)}")
g3 = T_.test_negPE - T_.test_anchor
print(f"raw -PE minus anchor-only: mean {g3.mean():+.3f}, better in {(g3 > 0).sum()}/{len(g3)}")
