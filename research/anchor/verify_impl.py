import sys; sys.path.insert(0, "../basket")
from common import *
from scipy.stats import norm
A, C, raw = setup()
print("config:", C.PCT_HALF_LIFE, C.MOOD_BAND_INNER, C.MOOD_BAND_OUTER, C.PE_METHOD_BREAKS)
pe, ey, applied = A.splice_pe_breaks(raw); print("splices applied:", applied)
d = pickle.load(open("../basket/pre_splice.pkl", "rb")); P, E = d["P"], d["E"]
P["pe_pct"] = A.adaptive_percentile(pe, half_life=1260); P["ey_pct"] = A.adaptive_percentile(ey, half_life=1260)
for v in E: P["var"][v]["pct"] = A.adaptive_percentile(raw[v].values, half_life=1260)
for prof in ("measured", "broad"):
    preds, _ = A.resolve_profile(prof, E)
    app = A._calculate_historical_mood_impl(raw, list(preds))
    r = raw_mood(P, list(preds)); mine = np.clip(-30 * norm.ppf(np.clip((1 - r) / 2, 0.001, 0.999)), -100, 100)
    k = ~app["Is_Warmup"].to_numpy()
    print(f"{prof}: max |app − research| after warm-up {np.max(np.abs(app['Mood_Score'].to_numpy()[k] - mine[k])):.2e}"
          f" · today {app['Mood_Score'].iloc[-1]:+.1f} {app['Mood'].iloc[-1]} · OU θ {app['OU_Theta'].iloc[-1]:.4f} "
          f"μ {app['OU_Mu'].iloc[-1]:+.1f} half-life {app['OU_Half_Life'].iloc[-1]:.0f}d")
    sh = app.loc[k, "Mood"].value_counts(normalize=True).mul(100).round(1).to_dict(); print("   band shares %:", sh)
# The splice must leave every row before the break unchanged (profile engine, not just the anchor).
import config
saved = config.PE_METHOD_BREAKS
A.PE_METHOD_BREAKS = ()
nos = A._calculate_historical_mood_impl(raw, list(A.resolve_profile("measured", E)[0]))["Mood_Score"].to_numpy()
A.PE_METHOD_BREAKS = saved
yes = A._calculate_historical_mood_impl(raw, list(A.resolve_profile("measured", E)[0]))["Mood_Score"].to_numpy()
i = int(raw.index[raw.DATE == pd.Timestamp("2021-03-31")][0])
print("Measured: rows before the break unchanged by the splice:", bool(np.allclose(nos[:i], yes[:i], atol=1e-9)), "· max change after:", round(float(np.max(np.abs(nos[i:] - yes[i:]))), 1))
