from common import *
d = pickle.load(open("pre.pkl", "rb")); P, E, raw = d["P"], d["E"], d["raw"]
n = P["n"]; HS = n - int(round(n * 0.25)); W0 = P["min_warmup"]
nifty = raw["NIFTY"].to_numpy(float); F = {h: fwd(nifty, h) for h in H_ALL}
cps = P["cps"]
def seg_series(vals_per_cp):
    out = np.zeros(n)
    for k, cp in enumerate(cps):
        s0 = cps[k - 1] + 1 if k > 0 else 0
        out[s0:cp + 1] = vals_per_cp[k]
    return out
def blended(arr):
    b = np.empty(len(arr)); b[0] = arr[0]
    for k in range(1, len(arr)): b[k] = BLEND * arr[k] + (1 - BLEND) * b[k - 1]
    return b
anchor = mood(P, [], mode="anchor")
def partial(x, y, z, s0, s1):
    ok = np.isfinite(x[s0:s1]) & np.isfinite(y[s0:s1]) & np.isfinite(z[s0:s1])
    X, Y, Z = (rankdata(a[s0:s1][ok]) for a in (x, y, z))
    rx = X - np.polyval(np.polyfit(Z, X, 1), Z); ry = Y - np.polyval(np.polyfit(Z, Y, 1), Z)
    return float(np.corrcoef(rx, ry)[0, 1])
A_dev = score(anchor, F, W0, HS)[0]; A_hold = score(anchor, F, HS, n, H_VAL)[0]
print(f"ANCHOR-ONLY engine: dev {A_dev:+.3f}  holdout(20,60) {A_hold:+.3f}")
rows = []
for v in E:
    V = P["var"][v]
    bc = blended(V["pc"]); sign_t = seg_series(np.where(bc >= 0, 1.0, -1.0))
    flips = int((np.diff(np.sign(np.where(bc >= 0, 1, -1))) != 0).sum())
    c = sign_t * (1.0 - 2.0 * V["pct"]); c[:W0] = np.nan
    lvl = raw[v].to_numpy(float).copy(); lvl[:W0] = np.nan
    m1 = mood(P, [v])
    dv, _ = score(c, F, W0, HS); hd, _ = score(c, F, HS, n, H_VAL)
    _, hd_all = score(c, F, HS, n)
    blk = [rho(c[a:b], F[60][a:b]) for a, b in blocks(HS, n)]
    blkd = [rho(c[a:b], F[60][a:b]) for a, b in blocks(W0, HS)]
    rows.append(dict(var=v,
        flips=flips, pos_share=round(float((bc >= 0).mean()), 2),
        w=round(float(np.mean(np.abs(bc))), 2),
        proxyPE=round(rho(c, anchor), 2),
        c_dev=round(dv, 3), c_hold=round(hd, 3),
        h125=round(hd_all[125], 2), h250=round(hd_all[250], 2),
        dev_blk60=f"{sum(r > 0 for r in blkd)}/{len(blkd)}", hold_blk60=f"{sum(r > 0 for r in blk)}/{len(blk)}",
        part_dev=round(np.mean([partial(c, F[h], anchor, W0, HS) for h in (20, 60)]), 3),
        part_hold=round(np.mean([partial(c, F[h], anchor, HS, n) for h in (20, 60)]), 3),
        eng1_dev=round(score(m1, F, W0, HS)[0] - A_dev, 3),
        eng1_hold=round(score(m1, F, HS, n, H_VAL)[0] - A_hold, 3)))
T = pd.DataFrame(rows).sort_values("eng1_dev", ascending=False)
pd.set_option("display.width", 250)
print(T.to_string(index=False))
T.to_pickle("single.pkl")
