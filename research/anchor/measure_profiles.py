import sys, json; sys.path.insert(0, "../basket")
from common import *
from scipy.stats import norm
A, C, raw = setup()
import validation as Vd
E = eligible(raw, C)
d0 = pickle.load(open("../basket/pre.pkl", "rb")); P_old = d0["P"]
negpe = -raw["NIFTY50_PE"].to_numpy(float)
def frame(score, warm):
    return pd.DataFrame({"DATE": raw.DATE, "NIFTY": raw.NIFTY, "Mood_Score": score, "Is_Warmup": warm})
warm = np.arange(len(raw)) < 252
rows, records = [], {}
pe, ey, _ = A.splice_pe_breaks(raw)
anc = np.clip(-30 * norm.ppf(np.clip(A.adaptive_percentile(pe, half_life=1260), 0.001, 0.999)), -100, 100)
for name, old_sig, new_df in [("PE anchor alone (B)", None, frame(anc, warm))] + [
        (k, None, None) for k in C.PREDICTOR_PROFILES]:
    if name in C.PREDICTOR_PROFILES:
        preds, _ = A.resolve_profile(name, E)
        new_df = A._calculate_historical_mood_impl(raw, list(preds))
        old_sig = ou_scale(raw_mood(P_old, list(preds)))
    rn = Vd.validate(new_df, baseline=negpe, n_permutations=200)
    ro = Vd.validate(frame(old_sig, warm), baseline=negpe, n_permutations=200) if old_sig is not None else None
    rows.append(dict(profile=name, n=(len(preds) if name in C.PREDICTOR_PROFILES else 0),
                     old_hold=(round(ro.holdout_rho, 3) if ro else None), new_hold=round(rn.holdout_rho, 3),
                     old_dev=(round(ro.dev_rho, 3) if ro else None), new_dev=round(rn.dev_rho, 3),
                     p=round(rn.p_value, 3), verdict=rn.verdict,
                     h20=round(rn.per_horizon[20], 3), h60=round(rn.per_horizon[60], 3), h125=round(rn.per_horizon[125], 3), h250=round(rn.per_horizon[250], 3),
                     today=round(float(new_df["Mood_Score"].iloc[-1]), 1)))
    if name in C.PREDICTOR_PROFILES:
        records[name] = dict(n=len(preds), dev_rho=round(rn.dev_rho, 4), holdout_rho=round(rn.holdout_rho, 4), p_value=round(rn.p_value, 3),
                             verdict=rn.verdict, per_horizon={h: round(v, 3) for h, v in rn.per_horizon.items()})
    base, ctx = rn.baseline_rho, (rn.holdout_start, rn.n_holdout, rn.validated_horizons, rn.descriptive_horizons)
T = pd.DataFrame(rows); pd.set_option("display.width", 220); print(T.to_string(index=False))
print("baseline −PE holdout", round(base, 4), "| holdout from", ctx)
json.dump(dict(records=records, baseline=round(base, 4), ctx=[str(c) for c in ctx]), open("records.json", "w"), indent=1)
