from common import *
d = pickle.load(open("pre.pkl", "rb")); P, E, raw = d["P"], d["E"], d["raw"]
import config as C
n = P["n"]; HS = n - int(round(n * 0.25)); W0 = P["min_warmup"]
nifty = raw["NIFTY"].to_numpy(float); F = {h: fwd(nifty, h) for h in H_ALL}
res = lambda k: (list(E) if C.PREDICTOR_PROFILES[k]["predictors"] is None else [p for p in C.PREDICTOR_PROFILES[k]["predictors"] if p in E])
S = {"anchor": mood(P, [], mode="anchor"), **{k: mood(P, res(k)) for k in C.PREDICTOR_PROFILES}}
negpe = -raw["NIFTY50_PE"].to_numpy(float); negpe[:W0] = np.nan; S["-PE"] = negpe
# The dev metric exactly as validation.py partitions it (blocks from row 0) vs from the warm-up end,
# then 40 alternative partitions: start offset 0..195 rows x 4..10 blocks.
print("dev metric, validation.py's partition (from row 0) vs from warm-up end:")
for k in ("anchor", "measured", "broad", "-PE"):
    print(f"  {k:9s} {score(S[k], F, 0, HS)[0]:+.3f}  vs  {score(S[k], F, W0, HS)[0]:+.3f}")
parts = [(W0 + off, nb) for off in range(0, 200, 15) for nb in (4, 6, 8, 10)]
D = {k: np.array([score(S[k], F, s0, HS, nb=nb)[0] for s0, nb in parts]) for k in S}
print(f"\n{len(parts)} dev partitions — profile minus anchor-only:")
print(f"{'profile':11s} {'mean':>7s} {'min':>7s} {'max':>7s} {'beats anchor':>13s}   raw dev range")
for k in S:
    if k == "anchor": continue
    x = D[k] - D["anchor"]
    print(f"{k:11s} {x.mean():+7.3f} {x.min():+7.3f} {x.max():+7.3f} {int((x > 0).sum()):>6d}/{len(x)}   {D[k].min():+.3f} .. {D[k].max():+.3f}")
# Holdout: same idea, offsets 0..120 x 4..8 blocks, validated horizons.
hp = [(HS + off, nb) for off in range(0, 125, 10) for nb in (4, 6, 8)]
Hh = {k: np.array([score(S[k], F, s0, n, H_VAL, nb=nb)[0] for s0, nb in hp]) for k in S}
print(f"\n{len(hp)} holdout partitions — profile minus anchor-only:")
for k in S:
    if k == "anchor": continue
    x = Hh[k] - Hh["anchor"]
    print(f"{k:11s} {x.mean():+7.3f} {x.min():+7.3f} {x.max():+7.3f} {int((x > 0).sum()):>6d}/{len(x)}   {Hh[k].min():+.3f} .. {Hh[k].max():+.3f}")
