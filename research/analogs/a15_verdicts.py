"""The app's own verdict on every profile: precedent.build (v2.15.0 and later) on the frames in profiles.pkl.
ARTHAGATI_REPO must point at a checkout that has precedent.py (main, v2.15.0+); this branch does not."""
import os, sys, pickle
REPO = os.path.abspath(os.environ.get("ARTHAGATI_REPO") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
if not os.path.isfile(os.path.join(REPO, "precedent.py")):
    raise SystemExit(f"{REPO} has no precedent.py: set ARTHAGATI_REPO to a v2.15.0+ checkout.")
sys.path.insert(0, REPO)
import precedent as P

profiles = pickle.load(open("profiles.pkl", "rb"))
for name, f in profiles.items():
    r = P.build(f)
    spread = " ".join(f"+{h}D {r.spread['Holdout'][str(h)]:+.1f}/{r.spread['Development'][str(h)]:+.1f}"
                      if r.spread["Holdout"][str(h)] is not None and r.spread["Development"][str(h)] is not None
                      else f"+{h}D —" for h in r.horizons)
    print(f"{name:12s} {r.verdict:17s} p {r.p_value:.3f} · tested {r.validated_horizons} · "
          f"Bullish−Bearish holdout/before {spread} · today {r.today.get('band')}")
