"""How often Validation's test finds a valuation effect that is there: the figures in validation.POWER.

    python tools/measure_power.py sheet.csv [seed]

Random markets (random_market.py) with a pull added: when NIFTY is 20% cheap against its five-year average PE, it
earns 5, 10 or 20% a year more until it is not. The engine (PE Only) scores each, and the share of them that beats
95% of the markets with no pull is the power. 250 markets a run, about two minutes; the figures average two seeds.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import arthagati as app  # noqa: E402
import random_market  # noqa: E402
import validation as val  # noqa: E402

MARKETS = 250
AVERAGE = 1 - 0.5 ** (1 / 1260)         # five-year half-life

if __name__ == "__main__":
    df = app.parse_sheet(Path(sys.argv[1]).read_text())
    nifty = df["NIFTY"].to_numpy(float)
    n = len(df)
    earnings = np.log(nifty / df["NIFTY50_PE"].to_numpy(float))
    base = np.log(random_market.simulate_prices(nifty, MARKETS, seed=int(sys.argv[2]) if len(sys.argv) > 2 else 7))
    steps = np.diff(base, axis=1)
    hold = slice(n - int(round(n * val.HOLDOUT_FRACTION)), n)

    def rhos(pull: float) -> tuple[np.ndarray, np.ndarray]:
        log_price = base.copy()
        usual = log_price[:, 0] - earnings[0]
        for t in range(1, n):
            cheap = usual - (log_price[:, t - 1] - earnings[t - 1])
            log_price[:, t] = log_price[:, t - 1] + steps[:, t - 1] + pull * cheap / 0.2 / 252
            usual = usual + AVERAGE * (log_price[:, t] - earnings[t] - usual)
        prices = np.exp(log_price)
        mood = np.where(np.arange(n) < app.CORR_MIN_WARMUP, np.nan, app._score_random_markets_impl(df, [], prices))
        return (val.score_window_rows(mood, prices, slice(0, n), val.VERDICT_HORIZONS, 1),
                val.score_window_rows(mood, prices, hold, val.VERDICT_HORIZONS))

    bars = [np.quantile(r, 0.95) for r in rhos(0.0)]
    for pull in val.POWER:
        found = [float((r > bar).mean()) for r, bar in zip(rhos(pull / 100), bars)]
        print(f"+{pull}% a year: every scored day {found[0]:.0%}, holdout blocks {found[1]:.0%}", flush=True)
