from common import *
t = time.time()
A, C, raw = setup()
E = eligible(raw, C)
print(len(raw), raw.DATE.iloc[0].date(), raw.DATE.iloc[-1].date(), "eligible", len(E))
P = precompute(A, C, raw, E)
print("precompute", round(time.time() - t, 1), "s")
pickle.dump(dict(P=P, E=E, raw=raw), open("pre.pkl", "wb"))
# Replica check against the app's own engine for two profiles.
for prof in ("measured", "broad"):
    preds, _ = A.resolve_profile(prof, E)
    t = time.time(); app = A._calculate_historical_mood_impl(raw, list(preds))["Mood_Score"].to_numpy(); ta = time.time() - t
    t = time.time(); mine = mood(P, list(preds)); tm = time.time() - t
    ok = np.isfinite(mine)
    print(prof, len(preds), "max |diff|", float(np.nanmax(np.abs(app[ok] - mine[ok]))), f"app {ta:.1f}s replica {tm*1000:.0f}ms")
