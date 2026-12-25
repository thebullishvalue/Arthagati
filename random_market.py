"""
Arthagati — Random markets: what the tests give away for nothing.

A score built on PE falls when price falls. Inside a block of a few hundred days "low price, then higher price"
turns up even when nothing can be predicted, because a low is only a low if price rose afterwards. So a cheap-is-good
score earns a positive rank correlation, and a positive gap between its Bullish and Bearish days, in a market where
it knows nothing.

Until v2.17.0 Validation and Precedent compared the score with copies of itself shifted in time. A shift breaks the
tie between the score and the prices it was built from, so the copies scored about zero and the free part was counted
as skill. On the reference sheet (Measured, holdout): rho +0.455 read p 0.005 against shifted copies, while markets
that cannot be predicted average +0.32 and reach +0.455 about one time in eight.

The null here keeps the tie. Each market is NIFTY's own daily returns redrawn in blocks, so its volatility and drift
are real and its past says nothing about its future; PE follows from it through the sheet's real earnings; and the
engine is run on it exactly as it is on the sheet. A p-value is the share of these markets that did at least as well.

What it does not do. The other predictors are the sheet's own, except price-to-book and dividend yield, which carry
price in them and are moved with it. Breadth and VIX move with the real market, not the random one. Earnings do not
react to the simulated price.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata

#: Markets drawn. A p near 0.05 is known to about ±0.01 with this many. With 200 it was ±0.02, and the default
#: profile's band order read 0.047 on one draw where 2,000 markets put it at 0.069.
N_MARKETS: int = 1000

#: Sessions redrawn together. Keeps volatility clustering; far shorter than the horizons tested. One day and 125
#: days gave the same reading on the reference sheet.
BLOCK: int = 20

SEED: int = 12345

#: Fewer usable markets than this and no p-value is quoted.
MIN_MARKETS: int = 50

#: Predictors that are a ratio to price, and the power of price each carries.
PRICE_POWER: dict[str, float] = {"NIFTY50_PB": 1.0, "NIFTY50_DY": -1.0}


@dataclass
class RandomMarkets:
    """One row per market, one column per row of the sheet."""
    nifty: np.ndarray
    pe: np.ndarray
    mood: np.ndarray

    def __len__(self) -> int:
        return len(self.nifty)


def simulate_prices(nifty: np.ndarray, n_markets: int = N_MARKETS, block: int = BLOCK,
                    seed: int = SEED) -> np.ndarray:
    """``n_markets`` price paths from ``nifty``'s own daily log returns, redrawn in circular blocks."""
    nifty = np.asarray(nifty, dtype=np.float64)
    r = np.diff(np.log(nifty))
    m = r.size
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, m, (n_markets, m // block + 1))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n_markets, -1)[:, :m] % m
    return nifty[0] * np.exp(np.concatenate([np.zeros((n_markets, 1)), np.cumsum(r[idx], axis=1)], axis=1))


def forward_returns(nifty: np.ndarray, h: int) -> np.ndarray:
    """Fractional return over the next ``h`` sessions, along the last axis."""
    out = np.full(nifty.shape, np.nan)
    if nifty.shape[-1] > h:
        out[..., :-h] = nifty[..., h:] / nifty[..., :-h] - 1.0
    return out


def rho_rows(x: np.ndarray, y: np.ndarray, min_obs: int) -> np.ndarray:
    """Spearman rho of each row of ``x`` with the same row of ``y``. Missing days are the same in every market."""
    ok = np.isfinite(x).all(axis=0) & np.isfinite(y).all(axis=0)
    if ok.sum() < min_obs:
        return np.full(len(x), np.nan)
    a, b = rankdata(x[:, ok], axis=1), rankdata(y[:, ok], axis=1)
    a -= a.mean(axis=1, keepdims=True)
    b -= b.mean(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (a * b).sum(axis=1) / np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))


def share_as_high(actual: float, simulated: np.ndarray) -> tuple[float, float]:
    """(one-sided p, mean) of ``actual`` against the markets where the statistic exists; NaN if too few do."""
    s = np.asarray(simulated, dtype=np.float64)
    s = s[np.isfinite(s)]
    if s.size < MIN_MARKETS or not np.isfinite(actual):
        return float("nan"), float("nan")
    return float((1 + (s >= actual).sum()) / (1 + s.size)), float(s.mean())
