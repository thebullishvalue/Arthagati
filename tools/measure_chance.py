"""Measure every profile on 1,000 random markets and write chance.npz, which the app ships with.

    python tools/measure_chance.py sheet.csv [processes]

``sheet.csv`` is the source sheet saved as CSV. It stays on your machine: only a few statistics per random market are
written. Run it again when the engine, a profile's columns or a test changes, and about once a year. Two to four minutes
on four processors.
"""

import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import arthagati as app  # noqa: E402
import chance  # noqa: E402
import precedent as prec  # noqa: E402
import validation as val  # noqa: E402
from config import PREDICTOR_PROFILES  # noqa: E402


def _measure(job):
    path, profile = job
    df = app.known_at_close(app.parse_sheet(Path(path).read_text()))
    predictors, missing = app.resolve_profile(profile, app.eligible_predictors(df))
    with app.quiet_engine_logs():
        mood = app._calculate_historical_mood_impl(df, predictors)
    c = chance.measure(mood, app.score_random_markets(df, predictors))
    r = val.validate(mood, c, baseline=-df["NIFTY50_PE"].to_numpy(),
                     picked=bool(PREDICTOR_PROFILES[profile].get("picked")))
    q = prec.build(mood, c)
    # config.py's record of this profile, ready to paste
    record = {"n": len(predictors), **{k: round(getattr(r, k), 4) for k in (
        "rho", "chance_rho", "p_value", "holdout_rho", "holdout_chance", "holdout_p")}, "verdict": r.verdict}
    return profile, missing, chance.key(predictors), c, record, (
        f"-PE {r.baseline_rho:.4f}, margin p {r.margin_p:.3f}; bands: {q.verdict}, p {q.p_value:.3f}")


if __name__ == "__main__":
    path, procs = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4
    results = {}
    with Pool(procs) as pool:
        for profile, missing, k, c, record, note in pool.imap_unordered(_measure, [(path, p) for p in PREDICTOR_PROFILES]):
            results[k] = c
            print(profile, record, note, *([f"missing: {missing}"] if missing else []), flush=True)
    sheet = app.parse_sheet(Path(path).read_text())
    chance.save(sheet["DATE"].iloc[0], len(sheet), results)
    print("wrote", chance.STORE)
