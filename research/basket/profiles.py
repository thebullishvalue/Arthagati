from common import *
d = pickle.load(open("pre.pkl", "rb")); P, E, raw = d["P"], d["E"], d["raw"]
A, C = None, __import__("config")
n = P["n"]; HS = n - int(round(n * 0.25)); W0 = P["min_warmup"]
nifty = raw["NIFTY"].to_numpy(float); F = {h: fwd(nifty, h) for h in H_ALL}
negpe = -raw["NIFTY50_PE"].to_numpy(float); negpe[:W0] = np.nan
def resolve(k):
    spec = C.PREDICTOR_PROFILES[k]["predictors"]
    return list(E) if spec is None else [p for p in spec if p in E]
def perm_p(sig, s0, s1, hs=H_VAL, n_perm=200, seed=12345):
    m = s1 - s0; ms = max(60, max(hs)); actual = abs(score(sig, F, s0, s1, hs)[0])
    rng = np.random.default_rng(seed); full = sig.copy(); seg = sig[s0:s1].copy(); beat = 0
    for _ in range(n_perm):
        full[s0:s1] = np.roll(seg, int(rng.integers(ms, m - ms)))
        beat += abs(score(full, F, s0, s1, hs)[0]) >= actual
    return (beat + 1) / (n_perm + 1)
# Yearly blocks across the whole causal history, for paired comparisons.
yrs = raw["DATE"].dt.year.to_numpy()
YB = [(int(np.where(yrs == y)[0][0]), int(np.where(yrs == y)[0][-1]) + 1) for y in range(2007, 2027)]
YB = [(max(a, W0), b) for a, b in YB if b - max(a, W0) >= 120]
def yearly(sig, h):
    return np.array([rho(sig[a:b], F[h][a:b]) for a, b in YB])
anchor = mood(P, [], mode="anchor")
sigs = {"anchor-only (PE alone)": anchor, "−PE level (validation baseline)": negpe}
for k in C.PREDICTOR_PROFILES:
    sigs[f"{k} ({len(resolve(k))})"] = mood(P, resolve(k))
rows = []
ya = {h: yearly(anchor, h) for h in (20, 60, 125)}
hb_a = {h: np.array([rho(anchor[a:b], F[h][a:b]) for a, b in blocks(HS, n)]) for h in (20, 60)}
for name, s in sigs.items():
    dv, _ = score(s, F, W0, HS); hd, _ = score(s, F, HS, n, H_VAL); _, ph = score(s, F, HS, n)
    hb = {h: np.array([rho(s[a:b], F[h][a:b]) for a, b in blocks(HS, n)]) for h in (20, 60)}
    dh = np.r_[hb[20] - hb_a[20], hb[60] - hb_a[60]]
    yd = {h: yearly(s, h) - ya[h] for h in (20, 60, 125)}
    ok = {h: np.isfinite(yd[h]) for h in yd}
    rows.append(dict(signal=name, dev=round(dv, 3), hold=round(hd, 3),
        h20=round(ph[20], 2), h60=round(ph[60], 2), h125=round(ph[125], 2), h250=round(ph[250], 2),
        p=round(perm_p(s, HS, n), 3),
        corr_anchor=round(rho(s, anchor), 2),
        hold_vs_anchor=round(dh.mean(), 3), hold_better=f"{int((dh > 0).sum())}/{len(dh)}",
        yr60_vs_anchor=round(np.nanmean(yd[60]), 3), yr60_better=f"{int((yd[60][ok[60]] > 0).sum())}/{int(ok[60].sum())}",
        yr60_t=round(np.nanmean(yd[60]) / (np.nanstd(yd[60], ddof=1) / np.sqrt(ok[60].sum())), 2),
        yr20_vs_anchor=round(np.nanmean(yd[20]), 3), yr125_vs_anchor=round(np.nanmean(yd[125]), 3)))
pd.set_option("display.width", 260)
T = pd.DataFrame(rows); print(T.to_string(index=False))
print("holdout starts", raw.DATE.iloc[HS].date(), "rows", n - HS, "; yearly blocks", len(YB))
T.to_pickle("profiles.pkl")
