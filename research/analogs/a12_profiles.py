"""Run the engine (current main) for every predictor profile, so the band study can be repeated on each."""
import os, sys, time; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "basket"))
from common import *
A, C, raw = setup(); E = eligible(raw, C); out = {}
for prof in C.PREDICTOR_PROFILES:
    t0 = time.time(); preds = list(A.resolve_profile(prof, E)[0])
    f = A._calculate_historical_mood_impl(raw, preds)
    out[prof] = f[["DATE", "Mood_Score", "NIFTY", "Is_Warmup"]].copy(); print(prof, len(preds), f"{time.time()-t0:.0f}s", flush=True)
f = A._calculate_historical_mood_impl(raw, []); out["anchor only"] = f[["DATE", "Mood_Score", "NIFTY", "Is_Warmup"]].copy()
pickle.dump(out, open("profiles.pkl", "wb"))
