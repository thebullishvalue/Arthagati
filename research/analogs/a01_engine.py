"""Run the app's engine (current main, Measured) once on the full sheet; check that the columns the analog
matcher reads are causal by re-running on truncated sheets."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "basket"))
from common import *
A, C, raw = setup()
E = eligible(raw, C)
preds = list(A.resolve_profile(C.DEFAULT_PROFILE if hasattr(C, "DEFAULT_PROFILE") else "measured", E)[0])
print("version", C.VERSION, "| profile preds", preds)
full = A._calculate_historical_mood_impl(raw, preds)
cols = ["Mood_Score", "Mood_Volatility", "Hurst", "Market_Entropy"]
print("columns present:", [c for c in cols if c in full.columns], "| rows", len(full), "| warm-up rows", int(full.Is_Warmup.sum()))
for cut in (2000, 3500):
    tr = A._calculate_historical_mood_impl(raw.iloc[:cut].reset_index(drop=True), preds)
    w = ~tr.Is_Warmup.to_numpy()
    out = []
    for c in cols:
        d = np.abs(full[c].to_numpy()[:cut][w] - tr[c].to_numpy()[w]); out.append(f"{c} max|diff| {np.nanmax(d):.2e}")
    print(f"truncated at {cut}:", " · ".join(out))
full.to_pickle("engine_main.pkl")
