"""
Arthagati — Signal Validation.

Measures whether the Mood Score has out-of-sample predictive power. It does
not fit anything; there is nothing here to overfit.

Why this module replaced Intelligence Mode
------------------------------------------
Intelligence Mode fitted a linear ensemble over engine outputs (mood, mood
divergence, the MSF composite and its four components) with Optuna, and
surfaced the result as a "Calibrated Conviction" signal. Measured on twenty
years of NIFTY data across three different predictor sets, it reduced the
signal's out-of-sample information ratio every time:

    predictor set    raw Mood Score    fitted ensemble    margin
    selected 4              +1.674             +1.239     -0.436
    current 12              +1.893             -0.444     -2.337
    all 37                  +1.753             +1.363     -0.390

The mechanism is visible in the weights. Only `mood` carries forward
information (holdout rho +0.31 at 90d); the MSF components sit within noise
of zero (-0.03 to +0.01). Maximising the information ratio across CV folds
rewards whatever fits in-sample, so the search loaded on the technicals — in
the 12-predictor run it assigned `mood` a weight of -0.37, inverting its one
useful input.

The quality gate caught this every time and refused to activate. A component
whose gate correctly rejects it on every real configuration is not a feature.

What survives is the measurement apparatus, which was worth building:
a held-back window and a chance to compare it with. Pointed at the Mood Score itself, it
answers the two questions the product needs answered: does the score rank what
NIFTY does next better than chance, and does it do so better than the PE ratio
it is built on?

What chance means here (v2.17.0): the engine run on markets nothing predicts,
drawn from NIFTY's own daily returns. The null used to be the score shifted in
time, which gave the score credit for falling when price falls; see
random_market.py for why, and for what it cost.

What the holdout is, exactly: the last 25% of the loaded sheet, re-scored on
every run. Its start moves forward as rows are added. There is no embargo
between it and the rows before it, because nothing is fitted on those rows; the
development rho's last forward windows do run into the holdout.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, asdict
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import random_market
from random_market import RandomMarkets

# Horizons reported. The verdict rests on VERDICT_HORIZONS alone, and on those of
# them the holdout is long enough for. The set is fixed: it used to be whichever
# horizons cleared the floor, so the day the sheet passed 5,000 rows +125D joined
# and the headline moved with no change in the market or the engine.
DEFAULT_HORIZONS: tuple[int, ...] = (20, 60, 125, 250)
VERDICT_HORIZONS: tuple[int, ...] = (20, 60, 125)

HOLDOUT_FRACTION: float = 0.25
N_BLOCKS: int = 6
MIN_SPEARMAN_OBS: int = 60

# Forward windows overlap: a holdout of H rows carries roughly H / horizon
# independent observations. Below this many, no threshold can separate signal
# from noise and the honest output is "not enough data".
MIN_INDEPENDENT_WINDOWS: float = 10.0

# The verdict answers both questions. Beating chance alone is not enough to be
# told in green: "cheap is good" with no engine may beat chance too.
VERDICT_ABOVE        = "Edge Above PE"           # beats chance, and beats −PE
VERDICT_LEVEL        = "Edge Not Above PE"       # beats chance; ahead of −PE, but not reliably
VERDICT_BELOW        = "Edge Below PE"           # beats chance; −PE alone does better
VERDICT_UNCOMPARED   = "Edge, No Baseline"       # beats chance; no PE to compare with
VERDICT_UNPROVEN     = "Not Established"         # the right way round, but random markets do it too
VERDICT_NO_EDGE      = "No Edge"                 # too small to matter, or the wrong way round
VERDICT_INSUFFICIENT = "Insufficient Data"
EDGE_VERDICTS = (VERDICT_ABOVE, VERDICT_LEVEL, VERDICT_BELOW, VERDICT_UNCOMPARED)

GATE_MAX_P_VALUE: float = 0.05
GATE_MIN_RHO: float = 0.10


@dataclass
class ValidationReport:
    verdict: str
    validated_horizons: list      # horizons the holdout can actually support
    descriptive_horizons: list    # reported, but too long to validate here
    holdout_rho: float
    p_value: float               # share of random markets that rank at least as well
    chance_rho: float            # what random markets average on the same statistic
    per_horizon: dict
    baseline_rho: float          # -PE alone, the model to beat
    baseline_per_horizon: dict
    margin: float                # holdout_rho - baseline_rho
    margin_p: float              # share of random markets where the engine leads -PE by at least this
    margin_chance: float         # the engine's average lead over -PE in random markets
    blocks_ahead: int            # holdout blocks in which the engine beat -PE
    n_blocks: int
    dev_rho: float
    dev_p: float
    dev_chance: float
    n_holdout: int
    holdout_start: str
    independent_windows: float
    horizons: list
    n_markets: int

    def to_dict(self) -> dict:
        return asdict(self)


def _blocks(start: int, stop: int, n_blocks: int) -> list[slice]:
    total = stop - start
    if total <= 0:
        return []
    size = max(MIN_SPEARMAN_OBS, total // max(n_blocks, 1))
    out, pos = [], start
    while pos < stop and len(out) < n_blocks:
        end = stop if len(out) == n_blocks - 1 else min(pos + size, stop)
        if end - pos >= MIN_SPEARMAN_OBS:
            out.append(slice(pos, end))
        pos = end
    return out


def _rho(x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < MIN_SPEARMAN_OBS:
        return np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r, _ = spearmanr(x[ok], y[ok])
    return float(r) if np.isfinite(r) else np.nan


def _forward_returns(nifty: np.ndarray, h: int) -> np.ndarray:
    n = len(nifty)
    out = np.full(n, np.nan)
    if n > h:
        out[: n - h] = nifty[h:] / nifty[: n - h] - 1.0
    return out


def independent_windows(n_rows: int, horizons: Iterable[int]) -> float:
    return float(n_rows) / max(max(int(h) for h in horizons), 1)


def score_window(
    signal: np.ndarray,
    nifty: np.ndarray,
    window: slice,
    horizons: Iterable[int] = DEFAULT_HORIZONS,
    n_blocks: int = N_BLOCKS,
) -> tuple[float, dict[int, float]]:
    """Mean Spearman rho over contiguous blocks x horizons inside `window`.

    Mean rather than mean/std: with a handful of correlated blocks the
    dispersion in an information ratio's denominator is mostly noise, and it
    made the statistic swing widely on resampling.
    """
    horizons = [int(h) for h in horizons]
    per: dict[int, list[float]] = {h: [] for h in horizons}
    for blk in _blocks(window.start or 0, window.stop or len(signal), n_blocks):
        for h in horizons:
            r = _rho(signal[blk], _forward_returns(nifty, h)[blk])
            if np.isfinite(r):
                per[h].append(r)
    allr = [r for v in per.values() for r in v]
    means = {h: (float(np.mean(v)) if v else 0.0) for h, v in per.items()}
    return (float(np.mean(allr)) if allr else 0.0), means


def verdict_horizons(n_holdout: int, horizons: Iterable[int] = DEFAULT_HORIZONS) -> list[int]:
    """The verdict's horizons this holdout is long enough to test. Precedent uses the same ones."""
    return [int(h) for h in horizons
            if h in VERDICT_HORIZONS and h <= n_holdout / MIN_INDEPENDENT_WINDOWS]


def score_window_rows(signal: np.ndarray, nifty: np.ndarray, window: slice, horizons: Iterable[int],
                      n_blocks: int = N_BLOCKS) -> np.ndarray:
    """``score_window``'s mean rho for every market at once: ``signal`` and ``nifty`` hold one per row."""
    blocks = _blocks(window.start or 0, window.stop or signal.shape[1], n_blocks)
    out = []
    for h in horizons:
        fwd = random_market.forward_returns(nifty, int(h))
        out += [random_market.rho_rows(signal[:, b], fwd[:, b], MIN_SPEARMAN_OBS) for b in blocks]
    out = [r for r in out if np.isfinite(r).any()]
    return np.mean(out, axis=0) if out else np.full(len(signal), np.nan)


def block_margins(signal: np.ndarray, baseline: np.ndarray, nifty: np.ndarray, window: slice,
                  horizons: Iterable[int], n_blocks: int = N_BLOCKS) -> list[float]:
    """How far ``signal`` out-ranks ``baseline`` in each block of the window."""
    rets = [_forward_returns(nifty, int(h)) for h in horizons]
    diffs = []
    for blk in _blocks(window.start or 0, window.stop or len(signal), n_blocks):
        d = [_rho(signal[blk], r[blk]) - _rho(baseline[blk], r[blk]) for r in rets]
        d = [x for x in d if np.isfinite(x)]
        if d:
            diffs.append(float(np.sum(d)))
    return diffs


def validate(
    mood_df: pd.DataFrame,
    markets: RandomMarkets,
    horizons: Iterable[int] = DEFAULT_HORIZONS,
    holdout_fraction: float = HOLDOUT_FRACTION,
    baseline: np.ndarray | None = None,
) -> ValidationReport:
    """Score the Mood Score on a holdout it had no part in shaping.

    ``baseline`` is the null model — by default the negated PE ratio, i.e.
    "cheap is good" with no engine at all. The engine has to beat that to
    justify itself.

    ``markets`` is the same engine, on the same predictors, run on markets
    nothing predicts. Every p-value here is one-sided and read off them: the
    claim is that a HIGH score precedes better returns.
    """
    horizons = [int(h) for h in horizons]
    n = len(mood_df)
    signal = mood_df["Mood_Score"].to_numpy(dtype=np.float64).copy()
    if "Is_Warmup" in mood_df.columns:
        signal[mood_df["Is_Warmup"].to_numpy(dtype=bool)] = np.nan
    nifty = mood_df["NIFTY"].to_numpy(dtype=np.float64)

    hold_start = n - int(round(n * holdout_fraction))
    dev, hold = slice(0, hold_start), slice(hold_start, n)

    hold_rho, per_h = score_window(signal, nifty, hold, horizons)

    # Forward windows overlap, so a holdout of H rows carries about H/horizon
    # independent observations. The verdict uses the horizons with enough of
    # them; the others are reported as descriptive.
    n_hold = n - hold_start
    validated = verdict_horizons(n_hold, horizons)
    descriptive = [h for h in horizons if h not in validated]
    # Everything compared below is scored on the same horizons.
    scored_on = validated or horizons
    dev_rho, _ = score_window(signal, nifty, dev, scored_on)

    base_rho, base_per_h = float("nan"), {}
    margin, margin_p, diffs = float("nan"), float("nan"), []
    if baseline is not None and np.isfinite(baseline).any():
        b = np.asarray(baseline, dtype=np.float64).copy()
        if "Is_Warmup" in mood_df.columns:
            b[mood_df["Is_Warmup"].to_numpy(dtype=bool)] = np.nan
        base_rho, _ = score_window(b, nifty, hold, scored_on)
        _, base_per_h = score_window(b, nifty, hold, horizons)

    warm = (mood_df["Is_Warmup"].to_numpy(dtype=bool) if "Is_Warmup" in mood_df.columns
            else np.zeros(n, dtype=bool))
    sim = np.where(warm, np.nan, markets.mood)
    sim_hold = score_window_rows(sim, markets.nifty, hold, scored_on)
    dev_p, dev_chance = random_market.share_as_high(
        dev_rho, score_window_rows(sim, markets.nifty, dev, scored_on))
    if validated:
        hold_rho, _ = score_window(signal, nifty, hold, validated)
    p, chance = random_market.share_as_high(hold_rho, sim_hold)

    margin_chance = float("nan")
    if np.isfinite(base_rho):
        margin = float(hold_rho - base_rho)
        diffs = block_margins(signal, b, nifty, hold, scored_on)
        sim_base = score_window_rows(np.where(warm, np.nan, -markets.pe), markets.nifty, hold, scored_on)
        margin_p, margin_chance = random_market.share_as_high(margin, sim_hold - sim_base)

    if not validated or not np.isfinite(p):
        verdict = VERDICT_INSUFFICIENT
    elif hold_rho < GATE_MIN_RHO:
        verdict = VERDICT_NO_EDGE
    elif p > GATE_MAX_P_VALUE:
        verdict = VERDICT_UNPROVEN
    elif not np.isfinite(base_rho):
        verdict = VERDICT_UNCOMPARED
    elif margin < 0:
        verdict = VERDICT_BELOW
    else:
        verdict = VERDICT_ABOVE if margin > 0 and margin_p <= GATE_MAX_P_VALUE else VERDICT_LEVEL
    iw = independent_windows(n_hold, validated or horizons)

    return ValidationReport(
        verdict=verdict,
        holdout_rho=hold_rho,
        p_value=p,
        chance_rho=chance,
        per_horizon=per_h,
        baseline_rho=float(base_rho),
        baseline_per_horizon=base_per_h,
        margin=margin,
        margin_p=margin_p,
        margin_chance=margin_chance,
        blocks_ahead=sum(d > 0 for d in diffs),
        n_blocks=len(diffs),
        dev_rho=dev_rho,
        dev_p=dev_p,
        dev_chance=dev_chance,
        n_holdout=int(n - hold_start),
        holdout_start=str(mood_df["DATE"].iloc[hold_start].date()),
        independent_windows=iw,
        horizons=list(horizons),
        n_markets=len(markets),
        validated_horizons=list(validated),
        descriptive_horizons=list(descriptive),
    )
