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

What is ranked (v2.25.0): every scored day at once. The verdict used to rank
inside six blocks of the last 25% of the sheet, about 200 days each, and
valuation works over years. A planted effect of 20% a year more when NIFTY is
20% cheap was found 13% of the time there and 78% of the time here (POWER). The
holdout is still reported, as the recent record. The price of using every day:
a profile whose columns were chosen on some of them is flattered, so Measured's
p is not clean, and with nine profiles the best p of the nine is not either.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, asdict
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import random_market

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
VERDICT_PICKED       = "Not a Clean Pass"        # beats chance, with columns chosen by how they did on these days
VERDICT_UNPROVEN     = "Not Established"         # the right way round, but random markets do it too
VERDICT_NO_EDGE      = "No Edge"                 # the wrong way round
VERDICT_INSUFFICIENT = "Insufficient Data"
VERDICT_UNTESTED     = "Not Tested"              # chance has not been measured for this set of columns

GATE_MAX_P_VALUE: float = 0.05

#: How often the verdict's test finds an effect that is there: extra return a year when NIFTY is 20% cheap against its
#: five-year average PE -> share of 500 simulated markets where p came out at 0.05 or less. PE Only, the reference sheet
#: (tools/measure_power.py). Nothing planted gives 5%.
POWER: dict[int, float] = {5: 0.17, 10: 0.38, 20: 0.78}


@dataclass
class ValidationReport:
    verdict: str
    validated_horizons: list      # horizons the verdict is computed on
    descriptive_horizons: list    # reported beside them
    rho: float                    # one ranking of every scored day
    p_value: float                # share of random markets that rank at least as well
    chance_rho: float             # what random markets average on the same statistic
    per_horizon: dict
    baseline_rho: float           # -PE alone, the model to beat
    baseline_per_horizon: dict
    margin: float                 # rho - baseline_rho
    margin_p: float               # share of random markets where the engine leads -PE by at least this
    margin_chance: float          # the engine's average lead over -PE in random markets
    holdout_rho: float            # the last quarter, ranked inside blocks: the recent record, not the verdict
    holdout_p: float
    holdout_chance: float
    n_scored: int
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


def verdict_horizons(n_scored: int, horizons: Iterable[int] = DEFAULT_HORIZONS) -> list[int]:
    """The verdict's horizons this many scored days are enough to test. Precedent uses the same ones."""
    return [int(h) for h in horizons
            if h in VERDICT_HORIZONS and h <= n_scored / MIN_INDEPENDENT_WINDOWS]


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


def validate(
    mood_df: pd.DataFrame,
    chance,
    horizons: Iterable[int] = DEFAULT_HORIZONS,
    holdout_fraction: float = HOLDOUT_FRACTION,
    baseline: np.ndarray | None = None,
    picked: bool = False,
) -> ValidationReport:
    """Rank every scored day by the Mood Score and ask whether NIFTY's next returns follow, better than chance.

    ``baseline`` is the null model — by default the negated PE ratio, i.e.
    "cheap is good" with no engine at all. The engine has to beat that to
    justify itself.

    ``picked`` says the columns were chosen by how they ranked returns on this
    sheet. A pass then shows the choosing worked, not that the score does.

    ``chance`` (chance.Chance) is the same engine, on the same predictors, run
    on markets nothing predicts. Every p-value here is one-sided and read off
    it: the claim is that a HIGH score precedes better returns. Without it no
    p-value is given and nothing is called an edge.
    """
    horizons = [int(h) for h in horizons]
    n = len(mood_df)
    signal = mood_df["Mood_Score"].to_numpy(dtype=np.float64).copy()
    if "Is_Warmup" in mood_df.columns:
        signal[mood_df["Is_Warmup"].to_numpy(dtype=bool)] = np.nan
    nifty = mood_df["NIFTY"].to_numpy(dtype=np.float64)

    hold_start = n - int(round(n * holdout_fraction))
    every, hold = slice(0, n), slice(hold_start, n)
    n_scored = int(np.isfinite(signal).sum())

    # Forward windows overlap, so H rows carry about H/horizon independent
    # observations. The verdict uses the horizons with enough of them.
    validated = verdict_horizons(n_scored, horizons)
    descriptive = [h for h in horizons if h not in validated]
    # Everything compared below is scored on the same horizons.
    scored_on = validated or horizons
    rho, _ = score_window(signal, nifty, every, scored_on, 1)
    _, per_h = score_window(signal, nifty, every, horizons, 1)
    hold_rho, _ = score_window(signal, nifty, hold, scored_on)

    none = np.array([])
    p, chance_rho = random_market.share_as_high(rho, chance.rho if chance else none)
    hold_p, hold_chance = random_market.share_as_high(hold_rho, chance.hold if chance else none)

    base_rho, base_per_h = float("nan"), {}
    margin = margin_p = margin_chance = float("nan")
    if baseline is not None and np.isfinite(baseline).any():
        b = np.where(np.isfinite(signal), np.asarray(baseline, dtype=np.float64), np.nan)
        base_rho, _ = score_window(b, nifty, every, scored_on, 1)
        _, base_per_h = score_window(b, nifty, every, horizons, 1)
        margin = float(rho - base_rho)
        margin_p, margin_chance = random_market.share_as_high(margin, chance.margin if chance else none)

    if not validated:
        verdict = VERDICT_INSUFFICIENT
    elif rho <= 0:
        verdict = VERDICT_NO_EDGE
    elif chance is None:
        verdict = VERDICT_UNTESTED
    elif not np.isfinite(p):
        verdict = VERDICT_INSUFFICIENT
    elif p > GATE_MAX_P_VALUE:
        verdict = VERDICT_UNPROVEN
    elif picked:
        verdict = VERDICT_PICKED
    elif not np.isfinite(base_rho):
        verdict = VERDICT_UNCOMPARED
    elif margin < 0:
        verdict = VERDICT_BELOW
    else:
        verdict = VERDICT_ABOVE if margin > 0 and margin_p <= GATE_MAX_P_VALUE else VERDICT_LEVEL

    return ValidationReport(
        verdict=verdict, validated_horizons=list(validated), descriptive_horizons=list(descriptive),
        rho=rho, p_value=p, chance_rho=chance_rho, per_horizon=per_h,
        baseline_rho=float(base_rho), baseline_per_horizon=base_per_h,
        margin=margin, margin_p=margin_p, margin_chance=margin_chance,
        holdout_rho=hold_rho, holdout_p=hold_p, holdout_chance=hold_chance,
        n_scored=n_scored, n_holdout=int(n - hold_start),
        holdout_start=str(mood_df["DATE"].iloc[hold_start].date()),
        independent_windows=independent_windows(n_scored, scored_on),
        horizons=list(horizons), n_markets=chance.n_markets if chance else 0,
    )
