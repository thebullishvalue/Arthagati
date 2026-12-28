"""
Arthagati — Chance: what the engine scores on markets nothing predicts, measured ahead of time.

Validation and Analogs compare the engine with itself on 1,000 random markets (random_market.py). Running it that many
times takes a large share of a processor-minute, or several, and until v2.23.0 the first visit to either page did so on
the server, again after every change to the sheet. Streamlit Community Cloud throttled the app for it.

The answer hardly depends on the day. On the reference sheet, sixty sessions fewer moved the average rho by
0.01 to 0.02. So each profile's results are measured once by tools/measure_chance.py and shipped in chance.npz: a few
statistics per random market, and nothing from the sheet but its first date and its length. A set of columns that is
not a profile, or a sheet that has moved on by a year, has none; the pages then offer to measure it, and never start on
their own.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

import precedent as prec
import random_market
import validation as val

STORE = Path(__file__).with_name("chance.npz")

#: Rows the sheet may gain or lose before the shipped results are out of date: about a year of sessions.
MAX_ROW_DRIFT: int = 250


@dataclass
class Chance:
    """One value per random market, on the horizons the verdicts use."""
    rho: np.ndarray             # one ranking of every scored day
    margin: np.ndarray          # that rho less -PE's
    hold: np.ndarray            # holdout rho, ranked inside blocks
    spread: np.ndarray          # Bullish minus Bearish, in spreads of return; NaN where a side was not reached
    points: dict = field(default_factory=dict)      # horizon -> average Bullish minus Bearish, percent points
    n_markets: int = 0
    measured: str = ""          # last date of the sheet it was measured on


def _warm(mood_df: pd.DataFrame) -> np.ndarray:
    return (mood_df["Is_Warmup"].to_numpy(dtype=bool) if "Is_Warmup" in mood_df.columns
            else np.zeros(len(mood_df), dtype=bool))


def measure(mood_df: pd.DataFrame, markets: random_market.RandomMarkets) -> Chance:
    """Every statistic the two verdicts need, on every market. ``mood_df`` gives the dates and the warm-up rows."""
    n = len(mood_df)
    hold = slice(n - int(round(n * val.HOLDOUT_FRACTION)), n)
    warm = _warm(mood_df)
    tested = val.verdict_horizons(int((~warm).sum()))
    scored_on = tested or list(val.DEFAULT_HORIZONS)
    sim = np.where(warm, np.nan, markets.mood)
    every = lambda signal: val.score_window_rows(signal, markets.nifty, slice(0, n), scored_on, 1)
    rho = every(sim)
    spread, points = (prec.market_spreads(markets, ~warm, slice(0, n), tested) if tested
                      else (np.full(len(markets), np.nan), {}))
    return Chance(rho=rho, margin=rho - every(np.where(warm, np.nan, -markets.pe)),
                  hold=val.score_window_rows(sim, markets.nifty, hold, scored_on),
                  spread=spread, points=points, n_markets=len(markets),
                  measured=str(pd.Timestamp(mood_df["DATE"].iloc[-1]).date()))


def key(predictors) -> str:
    return ",".join(sorted(predictors))


def save(first_date, rows: int, results: dict[str, Chance], path: Path = STORE) -> None:
    """``results`` maps ``key(predictors)`` to its measurement, all of them on one sheet."""
    arrays, sets = {}, []
    for i, (k, c) in enumerate(results.items()):
        sets.append({"key": k, "points": {str(h): v for h, v in c.points.items()},
                     "n_markets": c.n_markets, "measured": c.measured})
        for name in ("rho", "margin", "hold", "spread"):
            arrays[f"{name}_{i}"] = getattr(c, name).astype(np.float32)
    meta = {"first_date": str(pd.Timestamp(first_date).date()), "rows": int(rows), "sets": sets}
    np.savez_compressed(path, meta=np.array(json.dumps(meta)), **arrays)


@lru_cache(maxsize=2)
def _store(path: Path) -> tuple[dict, dict[str, Chance]]:
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        return meta, {s["key"]: Chance(
            **{name: z[f"{name}_{i}"].astype(np.float64) for name in ("rho", "margin", "hold", "spread")},
            points={int(h): v for h, v in s["points"].items()}, n_markets=s["n_markets"], measured=s["measured"])
            for i, s in enumerate(meta["sets"])}


def shipped(mood_df: pd.DataFrame, predictors, path: Path = STORE) -> Chance | None:
    """The results measured for this set, if it is a profile and the sheet is still the one they describe."""
    if not path.exists() or mood_df.empty:
        return None
    meta, sets = _store(path)
    n = len(mood_df)
    scored = int((~_warm(mood_df)).sum())
    horizons = val.verdict_horizons
    if (str(pd.Timestamp(mood_df["DATE"].iloc[0]).date()) != meta["first_date"]
            or abs(n - meta["rows"]) > MAX_ROW_DRIFT or horizons(scored) != horizons(meta["rows"] - n + scored)):
        return None
    return sets.get(key(predictors))
