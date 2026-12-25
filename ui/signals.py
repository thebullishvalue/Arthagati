"""
Arthagati — display-state derivation.

Every view needs the same reading of the same numbers: is the mood bullish,
is the WaveTrend stretched, where are the crossovers.
Previously each view derived this inline, so the Overview strip, the chart
pane and the summary line could disagree about the same day.

Nothing here computes a signal. It only classifies values the engine has
already produced, so a change to a band moves every view at once.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import MOOD_BAND_INNER, MOOD_BAND_OUTER


# ── Mood ────────────────────────────────────────────────────────────────────
# Bands are fixed (VISION §6) so "Bullish" means the same thing every day.
# High score = cheap versus recent history = constructive, hence a positive
# tone. This is a valuation reading, not a momentum reading.

def mood_state(score: float) -> tuple[str, str]:
    """→ (label, tone)."""
    if score >= MOOD_BAND_OUTER:
        return "VERY BULLISH", "pos"
    if score >= MOOD_BAND_INNER:
        return "BULLISH", "pos"
    if score <= -MOOD_BAND_OUTER:
        return "VERY BEARISH", "neg"
    if score <= -MOOD_BAND_INNER:
        return "BEARISH", "neg"
    return "NEUTRAL", "neutral"


def axis_state(level: float, median: float, above: str, below: str) -> str:
    """Which side of its own expanding median a regime axis is on.

    The rule the regime label itself is split by (``regime_axes``). Fixed cuts
    did not fit this series: entropy above 0.60 is every day in its history.
    """
    if not (np.isfinite(level) and np.isfinite(median)):
        return "—"
    return above if level > median else below


# ── Crossover detection (display markers only) ─────────────────

def wt_crossovers(wt1: np.ndarray, wt2: np.ndarray, warmup: int = 32):
    """Rows where the WaveTrend turns: (down from above zero, up from below zero).

    In the SCORE's terms; the pane's axis is reversed. Neither has been shown to
    say where NIFTY goes next, so they carry no bullish or bearish name.
    """
    p1 = np.concatenate([[np.nan], wt1[:-1]])
    p2 = np.concatenate([[np.nan], wt2[:-1]])
    ok = np.isfinite(wt1) & np.isfinite(wt2) & np.isfinite(p1) & np.isfinite(p2)
    up = ok & (wt1 > wt2) & (p1 <= p2) & (wt1 < 0)
    down = ok & (wt2 > wt1) & (p2 <= p1) & (wt1 > 0)
    if len(down) > warmup:
        down[:warmup] = False
        up[:warmup] = False
    return np.where(down)[0], np.where(up)[0]


def window(df: pd.DataFrame, timeframes: dict, tf: str, date_col: str = "DATE"):
    """Boolean mask for a named timeframe, selected by DATE not row count.

    Row-count windows stretch by ~1.4x on a trading-day series: "1Y" as
    ``.tail(365)`` spans 510 calendar days.
    """
    last = df[date_col].max()
    if tf == "YTD":
        cutoff = pd.Timestamp(year=last.year, month=1, day=1)
    elif timeframes.get(tf):
        cutoff = last - pd.Timedelta(days=timeframes[tf])
    else:
        return pd.Series(True, index=df.index)
    return df[date_col] >= cutoff
