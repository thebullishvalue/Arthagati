"""
Arthagati — Precedent: what followed each band, and whether the order held.

The Mood Score's labels claim an order. A day read Bullish should be followed by better NIFTY returns than a
day read Neutral, and a Neutral day by better ones than a Bearish day. This module measures that claim the way
validation.py measures the score's rank: on every scored day, with random markets for a null (random_market.py) and a
floor on independent windows below which a horizon is described rather than tested. Nothing is fitted.

What it replaced (v2.15.0)
--------------------------
The Analogs page used to show the ten past days nearest today by Mahalanobis distance over five engine
features, blended with 20-day path shape and recency, and the median NIFTY return after them. Rebuilt on every
trading day from 2009-11-13 to 2026-12-03 from what was known on that day (reference sheet, Measured profile):

    the matches' forecast ranked what followed at IC -0.047 (+20D), -0.042 (+60D), -0.056 (+90D)
    ten RANDOM past dates scored -0.011, -0.028, -0.050; the Mood Score alone +0.122, +0.177, +0.192
    when the matches showed 90%+ positive, NIFTY rose 55% of the time at +20D; under 30%, 77%
    as a forecast of the move, they lost to the plain historical average in 14 of 17 years

Re-weighting did not rescue it: nine feature sets x 10, 30 and 100 matches, none beat the Mood Score's own rank.
The matcher diluted the one feature that carries information with four that carry none.

Why the order, not the level
----------------------------
Precedent read as a LEVEL ("days like today returned +X%") was tested walk-forward against the plain historical
average known on each day, on squared error and on CRPS, every day from 2009-11-13. Each band's own average,
terciles and quintiles of the score, and terciles of PE raw and spliced lost at all four horizons (out-of-sample
R2 -1.6% to -126%). The 100 nearest days by Mood came closest: behind at +20D, level at +60D and +125D, ahead at
+250D on the pooled score (R2 +2.1%) but in only 10 of 16 years (t -0.24). None beat it robustly. The market's
return level moves with the era: in the 2021-2026 holdout every band returned less than it had before, Bullish
included. What looked steadier is the ORDER (same sheet and profile; these p-values are against band labels
shifted in time, the null of the day):

    Bullish minus Bearish, mean forward return     before holdout          holdout
      +20D                                           +2.3 pts  p 0.048      +2.4 pts  p 0.100
      +60D                                           +7.0 pts  p 0.014      +8.4 pts  p 0.002
      +125D                                         +15.1 pts  p 0.002     +13.9 pts  p 0.008
      +250D                                         +28.3 pts  p 0.002     +20.4 pts  p 0.002

and Bearish < Neutral < Bullish held in the outcomes known at 16 of 16 year-ends from 2010 at +60D and longer.
On other predictor sets the order is weaker before the holdout, which is why the verdict is computed live, on
whatever set produced the score, and never quoted from this note.

The correction (v2.17.0). Those p-values were too kind. The score falls when price falls, so Bullish days lead
Bearish ones inside a window even in a market nothing predicts, and shifting the labels hid that. Against random
markets the same holdout spreads are matched by roughly one market in five to one in three: the order pointed the
right way on both sides of the split, and the holdout cannot tell it from chance.

The test (v2.25.0) runs over every scored day. On the holdout alone it found a planted effect of 20% a year only 13% of
the time, and the holdout can hold a single Bearish episode. Both stretches are still shown beside the whole.

So the page reports, per band, what followed over the SAME history as all days (the comparison is with the days
around them, not with a forecast), whether the order beats chance, and the episodes each
band is made of, with the weight each carries.

Very Bullish and Very Bearish days count with their side. Very Bearish held 36 days in three episodes, all in
2007-2008 and none in the holdout: too few to measure on their own.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Iterable

import numpy as np
import pandas as pd

import random_market
import validation as val
from config import MOOD_BAND_INNER

#: The horizons Validation scores, so the two pages speak about the same windows.
HORIZONS: tuple[int, ...] = val.DEFAULT_HORIZONS

#: The three sides of the Mood Score's fixed bands, lowest first.
BANDS: tuple[str, ...] = ("Bearish", "Neutral", "Bullish")
BEARISH, NEUTRAL, BULLISH = 0, 1, 2

#: A break shorter than this many sessions continues the same episode: a score
#: that dips under the band edge for a week has not left the state it was in.
EPISODE_GAP: int = 20

#: A stretch shorter than this many sessions is a brief crossing of the band edge, not an episode: its days
#: still count in the band's base rate (they were read in the band), but it is not counted or shown as an
#: episode. A week; at the edge the score flickers across for two or three sessions at a time.
MIN_EPISODE_DAYS: int = 5

#: A band needs this many days in a window before its mean is reported there.
MIN_BAND_DAYS: int = 20

#: Fewer past episodes than this and a band's base rate is a handful of
#: events, not a rate; the page says so rather than quoting it plainly.
MIN_EPISODES: int = 8

#: A fall at least this deep inside the window counts as a drawdown event.
FALL_PCT: float = 10.0

VERDICT_HELD = "Order Held"
VERDICT_UNPROVEN = "Not Established"
VERDICT_PICKED = val.VERDICT_PICKED     # beats chance, with columns chosen by how they did on these days
VERDICT_NOT_HELD = "No Order"
VERDICT_INSUFFICIENT = "Insufficient Data"
VERDICT_UNTESTED = "Not Tested"          # chance has not been measured for this set of columns

SPLITS: tuple[str, ...] = ("All", "Development", "Holdout")


@dataclass
class PrecedentReport:
    verdict: str
    holdout_start: str
    n_holdout: int
    validated_horizons: list
    descriptive_horizons: list
    n_scored: int
    p_value: float
    #: random markets whose score reached both sides of the scale, i.e. those the p-value counts
    n_markets: int
    #: str(horizon) -> the average Bullish-minus-Bearish spread in random markets, over all scored days
    chance_spread: dict
    #: split -> str(horizon) -> Bullish mean minus Bearish mean, percent points (None when a side is thin)
    spread: dict
    #: split -> str(horizon) -> whether Bearish < Neutral < Bullish
    ordered: dict
    #: one row per split x band (and "All days") x horizon
    rows: list
    #: every episode of every band, oldest first
    episodes: list
    #: band -> split -> number of episodes with days in that split
    episode_counts: dict
    #: band -> days read in the band outside any episode (brief crossings of the edge)
    brief_days: dict = field(default_factory=dict)
    #: band -> every scored day read in the band; the denominator of an episode's weight
    band_days: dict = field(default_factory=dict)
    today: dict = field(default_factory=dict)
    horizons: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


# ── primitives ───────────────────────────────────────────────────────────────
def band_index(mood: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    """0 Bearish (<= -inner), 1 Neutral, 2 Bullish (>= +inner); -1 where the row cannot be read."""
    mood = np.asarray(mood, dtype=float)
    b = np.full(len(mood), -1, dtype=int)
    ok = np.isfinite(mood) if valid is None else (np.isfinite(mood) & valid)
    b[ok] = np.where(mood[ok] <= -MOOD_BAND_INNER, BEARISH,
                     np.where(mood[ok] >= MOOD_BAND_INNER, BULLISH, NEUTRAL))
    return b


def forward_returns(nifty: np.ndarray, h: int) -> np.ndarray:
    """NIFTY's close-to-close return over the next ``h`` rows, in percent; NaN where not yet known."""
    n = len(nifty)
    out = np.full(n, np.nan)
    if n > h:
        out[: n - h] = (nifty[h:] / nifty[: n - h] - 1.0) * 100.0
    return out


def forward_worst_fall(nifty: np.ndarray, h: int) -> np.ndarray:
    """The deepest close inside the next ``h`` rows below today's close, in percent (<= 0); NaN where unknown."""
    n = len(nifty)
    out = np.full(n, np.nan)
    if n > h:
        from numpy.lib.stride_tricks import sliding_window_view
        lows = sliding_window_view(nifty[1:], h).min(axis=1)[: n - h]
        out[: n - h] = np.minimum(lows / nifty[: n - h] - 1.0, 0.0) * 100.0
    return out


def independent_windows(days: np.ndarray, h: int) -> int:
    """How many non-overlapping ``h``-row forward windows the given rows hold (greedy, earliest first).

    Consecutive days share almost all of their forward window, so a band of 1,500 days at +250D is not 1,500
    observations; it is about as many as fit end to end. This is the count a reader should hold the base rate to.
    """
    count, nxt = 0, -1
    for d in np.sort(np.asarray(days, dtype=int)):
        if d >= nxt:
            count += 1
            nxt = d + h
    return count


def find_episodes(bands: np.ndarray, gap: int = EPISODE_GAP,
                  min_days: int = MIN_EPISODE_DAYS) -> list[tuple[int, int, int]]:
    """(band, first row, last row) for every stretch in one band; a break shorter than ``gap`` rows is bridged.

    Bands are bridged independently, so a short Neutral spell inside a long Bullish one is both a Neutral
    stretch and part of the Bullish one. That matches what the reader sees on the tape. Stretches with fewer
    than ``min_days`` days in the band are brief crossings and are left out.
    """
    out: list[tuple[int, int, int]] = []
    for k in (BEARISH, NEUTRAL, BULLISH):
        rows = np.flatnonzero(bands == k)
        if rows.size == 0:
            continue
        breaks = np.flatnonzero(np.diff(rows) > gap)
        starts = np.r_[rows[0], rows[breaks + 1]]
        ends = np.r_[rows[breaks], rows[-1]]
        for s, e in zip(starts, ends):
            if int(((rows >= s) & (rows <= e)).sum()) >= min_days:
                out.append((k, int(s), int(e)))
    return sorted(out, key=lambda t: t[1])


def _mean_by_band(R: np.ndarray, b: np.ndarray) -> np.ndarray:
    ok = (b >= 0) & np.isfinite(R)
    cnt = np.bincount(b[ok], minlength=3).astype(float)
    tot = np.bincount(b[ok], weights=R[ok], minlength=3)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt >= MIN_BAND_DAYS, tot / cnt, np.nan)


def _spread_stat(Rs: list[np.ndarray], sds: list[float], b: np.ndarray) -> float:
    """Mean over horizons of (Bullish mean - Bearish mean) / sd: one number across horizons of different scale."""
    vals = []
    for R, sd in zip(Rs, sds):
        m = _mean_by_band(R, b)
        if not (np.isfinite(m[BULLISH]) and np.isfinite(m[BEARISH])) or sd <= 0:
            return np.nan
        vals.append((m[BULLISH] - m[BEARISH]) / sd)
    return float(np.mean(vals)) if vals else np.nan


def market_spreads(markets: random_market.RandomMarkets, valid: np.ndarray | None, window: slice,
                   horizons: Iterable[int]) -> tuple[np.ndarray, dict[int, float]]:
    """The spread statistic on every random market, and the average spread in points at each horizon.

    A market whose score did not reach both sides of the scale for long enough has no spread, and is left out.
    """
    horizons = [int(h) for h in horizons]
    R = {h: random_market.forward_returns(markets.nifty, h)[:, window] * 100.0 for h in horizons}
    stats, points = np.full(len(markets), np.nan), {h: [] for h in horizons}
    for i in range(len(markets)):
        b = band_index(markets.mood[i], valid)[window]
        Rs = [R[h][i] for h in horizons]
        stats[i] = _spread_stat(Rs, [float(np.nanstd(r)) for r in Rs], b)
        for h, r in zip(horizons, Rs):
            m = _mean_by_band(r, b)
            points[h].append(m[BULLISH] - m[BEARISH])
    means = {}
    for h, v in points.items():
        v = np.array(v)[np.isfinite(v)]
        means[h] = float(v.mean()) if v.size >= random_market.MIN_MARKETS else None
    return stats, means


# ── the report ───────────────────────────────────────────────────────────────
def build(mood_df: pd.DataFrame, chance, horizons: Iterable[int] = HORIZONS,
          holdout_fraction: float = val.HOLDOUT_FRACTION, picked: bool = False) -> PrecedentReport:
    """Every day sorted into the band the engine read that day, and what NIFTY did next.

    ``chance`` (chance.Chance) is the same engine on markets nothing predicts; without it the order is not tested.
    """
    horizons = [int(h) for h in horizons]
    n = len(mood_df)
    dates = pd.to_datetime(mood_df["DATE"]).reset_index(drop=True)
    mood = mood_df["Mood_Score"].to_numpy(dtype=float)
    nifty = mood_df["NIFTY"].to_numpy(dtype=float)
    valid = (~mood_df["Is_Warmup"].to_numpy(dtype=bool)) if "Is_Warmup" in mood_df.columns else np.ones(n, bool)
    b = band_index(mood, valid)

    # Validation's horizons and its split, so a horizon tested there is tested here.
    hs = n - int(round(n * holdout_fraction))
    n_hold = n - hs
    n_scored = int((b >= 0).sum())
    validated = val.verdict_horizons(n_scored, horizons)
    descriptive = [h for h in horizons if h not in validated]
    idx = np.arange(n)
    masks = {"All": idx >= 0, "Development": idx < hs, "Holdout": idx >= hs}

    eps = find_episodes(b)
    ep_of_row = np.full(n, -1)
    for j, (k, a, e) in enumerate(eps):
        span = np.arange(a, e + 1)
        ep_of_row[span[b[span] == k]] = j
    # An episode counts in a split when any of its days falls there, so one that straddles the holdout start
    # counts on both sides (and once in All).
    ep_counts = {BANDS[k]: {s: sum(1 for j, (kk, _, _) in enumerate(eps)
                                   if kk == k and masks[s][ep_of_row == j].any()) for s in SPLITS}
                 for k in range(3)}

    rows, spread, ordered = [], {s: {} for s in SPLITS}, {s: {} for s in SPLITS}
    R_by_h = {h: forward_returns(nifty, h) for h in horizons}
    for h in horizons:
        R, D = R_by_h[h], forward_worst_fall(nifty, h)
        known = (b >= 0) & np.isfinite(R)
        for s in SPLITS:
            means = []
            for k, name in list(enumerate(BANDS)) + [(-1, "All days")]:
                sel = known & masks[s] & ((b == k) if k >= 0 else True)
                days = np.flatnonzero(sel)
                enough = days.size >= MIN_BAND_DAYS
                v, d = R[days], D[days]
                row = {
                    "split": s, "band": name, "horizon": h, "days": int(days.size),
                    "windows": independent_windows(days, h),
                    "episodes": int(len(np.unique(ep_of_row[days][ep_of_row[days] >= 0]))) if k >= 0 else None,
                    "mean": float(v.mean()) if enough else None,
                    "median": float(np.median(v)) if enough else None,
                    "up": float((v > 0).mean() * 100.0) if enough else None,
                    "worst_fall": float(d.mean()) if enough else None,
                    "fall_share": float((d <= -FALL_PCT).mean() * 100.0) if enough else None,
                }
                rows.append(row)
                if k >= 0:
                    means.append(row["mean"])
            ok3 = all(m is not None for m in means)
            spread[s][str(h)] = (means[BULLISH] - means[BEARISH]
                                 if means[BULLISH] is not None and means[BEARISH] is not None else None)
            ordered[s][str(h)] = bool(ok3 and means[0] < means[1] < means[2])

    # The verdict, over every scored day: the holdout alone holds a handful of episodes, and one side of it
    # sometimes a single one. The split is reported beside it.
    sides_ok = all(((b == k) & np.isfinite(R_by_h[h])).sum() >= MIN_BAND_DAYS
                   for k in (BEARISH, BULLISH) for h in validated)
    p, usable, points = float("nan"), 0, {}
    testable = bool(validated and sides_ok)
    if testable and chance is not None:
        Rs = [R_by_h[h] for h in validated]
        points = chance.points
        usable = int(np.isfinite(chance.spread).sum())
        p, _ = random_market.share_as_high(_spread_stat(Rs, [float(np.nanstd(r)) for r in Rs], b), chance.spread)
    if not testable or (chance is not None and not np.isfinite(p)):
        verdict = VERDICT_INSUFFICIENT
    else:
        ahead = all((spread["All"][str(h)] or 0.0) > 0 for h in validated)
        verdict = (VERDICT_NOT_HELD if not ahead else VERDICT_UNTESTED if chance is None else
                   VERDICT_UNPROVEN if p > val.GATE_MAX_P_VALUE else VERDICT_PICKED if picked else VERDICT_HELD)

    # Episodes, with what followed each: the mean over the episode's own days, per horizon.
    band_days = {k: int((b == k).sum()) for k in range(3)}
    episodes = []
    for j, (k, a, e) in enumerate(eps):
        own = np.flatnonzero(ep_of_row == j)
        fwd = {}
        for h in horizons:
            r = R_by_h[h][own]
            r = r[np.isfinite(r)]
            fwd[str(h)] = {"mean": float(r.mean()) if r.size else None, "known": int(r.size)}
        seg = mood[own]
        episodes.append({
            "band": BANDS[k], "start": str(dates[a].date()), "end": str(dates[e].date()),
            "days": int(own.size), "span": int(e - a + 1), "ongoing": bool(e == n - 1),
            # Not over yet either: the band could return within the gap and continue the same episode.
            "open": bool(n - e <= EPISODE_GAP),
            "mood_entry": float(mood[a]),
            "mood_extreme": float(seg[np.argmax(np.abs(seg))]) if seg.size else float("nan"),
            "nifty_change": float((nifty[e] / nifty[a] - 1.0) * 100.0),
            "weight": float(own.size / band_days[k] * 100.0) if band_days[k] else 0.0,
            "split": "Holdout" if a >= hs else ("Development" if e < hs else "Across"),
            "fwd": fwd,
        })

    in_episode = ep_of_row >= 0
    brief = {BANDS[k]: int(((b == k) & ~in_episode).sum()) for k in range(3)}

    today = {}
    last = int(np.flatnonzero(b >= 0)[-1]) if (b >= 0).any() else -1
    if last >= 0:
        cur = next((ep for ep in reversed(episodes) if ep["band"] == BANDS[b[last]] and ep["end"] == str(dates[last].date())), None)
        run = last
        while run > 0 and b[run - 1] == b[last]:
            run -= 1
        today = {"date": str(dates[last].date()), "mood": float(mood[last]), "band": BANDS[b[last]],
                 "since": cur["start"] if cur else str(dates[run].date()),
                 "days": cur["days"] if cur else int(last - run + 1),
                 "in_episode": cur is not None,
                 "episodes": sum(1 for ep in episodes if ep["band"] == BANDS[b[last]] and not ep["ongoing"])}

    return PrecedentReport(
        verdict=verdict, holdout_start=str(dates[hs].date()) if hs < n else "", n_holdout=int(n_hold), n_scored=n_scored,
        validated_horizons=validated, descriptive_horizons=descriptive,
        p_value=float(p), n_markets=usable,
        chance_spread={str(h): v for h, v in points.items()},
        spread=spread, ordered=ordered, rows=rows, episodes=episodes,
        episode_counts=ep_counts, brief_days=brief, band_days={BANDS[k]: v for k, v in band_days.items()},
        today=today, horizons=horizons,
    )
