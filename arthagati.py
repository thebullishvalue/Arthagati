# -*- coding: utf-8 -*-
"""
ARTHAGATI (अर्थगति) — Market Sentiment Analysis | An @thebullishvalue Product
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Physics-informed quantitative market-mood engine.

Pipeline (per Run Analysis):
    1. Data ingestion         — Google Sheets gviz API, cleaned by parse_sheet()
    2. Sentiment engine       — walk-forward correlations against the PE and EY
                                anchors, OU normalisation, Kalman filter
    3. WaveTrend & Anumaan    — two studies on the Mood Score: LazyBear's
                                oscillator, and anumaan.pine's learned 80% cone

Pages:
    • Mood Engine    — the score, Anumaan and WaveTrend on one stacked chart
    • Analogs        — what NIFTY did after each mood band (precedent.py)
    • Drivers        — the selectable columns, ranked by likeness to the anchor
    • Validation     — the held-out test, against chance and against −PE
    • Configuration  — the predictor profiles and their recorded measurements
"""

import logging
import os
import sys
import time
from datetime import datetime
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytz
import requests
import streamlit as st
from scipy.stats import rankdata

# ── Make ui/ + core/ importable when running `streamlit run arthagati.py`
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Structured terminal console (banner / phase / step / checkpoint / summary).
import boot

for attempt in boot.attempts():
    with attempt:
        from core.logger_config import console, generate_run_id, capture_library_output
        from core import anumaan as anumaan_engine
        import chance
        import random_market
        from ui.theme import (
            inject_css, one_stays,
            keep_columns,
            keep_view,
            kept_appearance,
            kept_columns,
            progress_bar,
        )
        from ui.components import (
            render_ticker,
            render_top_bar,
            render_nav_brand,
            render_notice_rail,
            render_empty_state,
            warmup_note,
        )
        from ui.market_days import last_closed_day, sessions_between
        from ui import format as fmt
        from ui import signals as sig
        from ui import usage
        from ui.tabs.tab_landing import render_landing_page
        from ui.tabs.tab_mood import render as render_mood
        from ui.tabs.tab_analogs import render as render_analogs
        from ui.tabs.tab_drivers import render as render_drivers
        from ui.tabs.tab_validation import render as render_validation
        from ui.tabs.tab_config import render as render_config
        from config import (
            COMPANY,
            PRODUCT_NAME,
            VERSION,  # noqa: E402
            EXPECTED_COLUMNS,
            DEPENDENT_VARS,
            NON_PREDICTOR_COLS,
            CIRCULAR_COLUMNS,
            DUPLICATE_COLUMNS,
            PREDICTOR_MIN_COVERAGE,
            PREDICTOR_MIN_UNIQUE,
            PREDICTOR_PROFILES,
            DEFAULT_PROFILE,
            REQUIRED_COLUMNS,
            TIMEFRAMES,
            CORR_HALF_LIFE,
            PCT_HALF_LIFE,
            MOOD_SCALE,
            KALMAN_CI_Z,
            KALMAN_HALF_LIFE,
            DATA_TTL,
            CORR_MIN_WARMUP,
            CORR_REBALANCE_PERIOD,
            REGIME_WINDOW,
            REGIME_MIN_HISTORY,
            REGIME_SMOOTH,
            WT_CHANNEL_LEN,
            WT_AVERAGE_LEN,
            WT_SIGNAL_LEN,
            WT_ALMA_OFFSET,
            WT_ALMA_SIGMA,
            WT_OB_QUANTILE_1,
            WT_OB_QUANTILE_2,
            WT_OB_LEVEL_1,
            WT_OB_LEVEL_2,
            ANUMAAN_H,
            ANUMAAN_COVER,
            ANUMAAN_TOUCH,
            ANUMAAN_ETA,
            OU_PROJ_SESSIONS,
            STALE_DATA_DAYS,
            MOOD_BAND_INNER,
            MOOD_BAND_OUTER,
        )
# Quiet noisy library loggers — the structured console handles user-facing output
logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
for _noisy in ("urllib3", "requests", "streamlit", "matplotlib"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="ARTHAGATI | Market Sentiment",
    page_icon="data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCI+PGNpcmNsZSBjeD0iMTIiIGN5PSIxMiIgcj0iMTAiIGZpbGw9Im5vbmUiIHN0cm9rZT0iIzNENkZFOCIgc3Ryb2tlLXdpZHRoPSIyIi8+PHBhdGggZD0iTTggMTRsMy01IDIgMyAzLTQiIGZpbGw9Im5vbmUiIHN0cm9rZT0iIzNENkZFOCIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiLz48L3N2Zz4=",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════════════════
# UI MODULE — Obsidian Quant design system
# ══════════════════════════════════════════════════════════════════════════════



# ══════════════════════════════════════════════════════════════════════════════
# DATA SOURCE
# ══════════════════════════════════════════════════════════════════════════════

# Google Sheets coordinates are read from environment variables.
# Set these in your deployment environment or .env file:
#   ARTHAGATI_SHEET_ID  = "<spreadsheet-id>"
#   ARTHAGATI_SHEET_GID = "<worksheet-gid>"
#
# The sheet must be accessible via the Google Visualization API (public with link).
# No service account authentication is needed — the gviz endpoint works without auth.

SHEET_ID  = os.environ.get("ARTHAGATI_SHEET_ID", "")
SHEET_GID = os.environ.get("ARTHAGATI_SHEET_GID", "")

# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION — schemas, hyperparameters, display constants
# ══════════════════════════════════════════════════════════════════════════════
# All of these live in config.py so the ui/ package can read them without
# importing this module. Streamlit runs this file as `__main__`, so a
# `from arthagati import ...` elsewhere re-executes it as a second module
# object rather than hitting sys.modules.


# ══════════════════════════════════════════════════════════════════════════════
# ENGINE LOG VERBOSITY
# ══════════════════════════════════════════════════════════════════════════════

from contextlib import contextmanager as _contextmanager

# Suppresses the engine's trailing per-call detail line. Used by the test
# suite and by any batch caller that runs the engine in a loop.
_CALIBRATION_QUIET: bool = False


@_contextmanager
def quiet_engine_logs():
    """Suppress engine detail logs for the duration of a batch run."""
    global _CALIBRATION_QUIET
    prev = _CALIBRATION_QUIET
    _CALIBRATION_QUIET = True
    try:
        yield
    finally:
        _CALIBRATION_QUIET = prev


# ══════════════════════════════════════════════════════════════════════════════
# DESIGN SYSTEM — ui/theme.css + ui/theme.py
# ══════════════════════════════════════════════════════════════════════════════
# inject_css() is called from main(), AFTER the appearance is resolved: the
# stylesheet and the charts must agree on one theme for the whole run, and the
# appearance control lives in the rail, i.e. further down the script.

# ── Boot banner: once per Streamlit process (the family console keeps the count) ──
capture_library_output()
console.banner(PRODUCT_NAME, VERSION, "Valuation-Anchored Sentiment · Ornstein-Uhlenbeck · Kalman · "
               "Walk-Forward Spearman", {"Maintainer": COMPANY, "Engine": "OU · Kalman · Decay-Spearman · WaveTrend · Anumaan"})


# ══════════════════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

# The engine paths below call _progress_bar(); route it to the themed
# progress card, which derives its phase number from the percentage
# (see RUN_PHASES in ui/theme.py).
_progress_bar = progress_bar


def alma(series, window, offset=0.85, sigma=6.0):
    """Arnaud Legoux Moving Average — exact match for TradingView ``ta.alma(src, len, offset, sigma)``.

    A Gaussian-weighted MA whose weight peak is shifted toward the most recent
    bars by ``offset`` (0.85 ⇒ responsive) with spread controlled by ``sigma``.
    Weights are indexed oldest→newest: ``w[j] = exp(-(j - m)² / (2s²))`` with
    ``m = floor(offset·(window-1))`` and ``s = window / sigma``, then normalised.

    Returns NaN for the first ``window-1`` bars (partial windows), matching
    Pine's requirement of a full window before emitting a value.
    """
    a = series.values if hasattr(series, 'values') else np.asarray(series, dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)
    n = len(a)
    idx = series.index if hasattr(series, 'index') else None

    if window <= 1 or n < window:
        # Degenerate: window 1 is the identity; too-short series is all-NaN.
        out = a.copy() if window <= 1 else np.full(n, np.nan, dtype=np.float64)
        return pd.Series(out, index=idx) if idx is not None else out

    m = np.floor(offset * (window - 1))
    s = window / sigma
    j = np.arange(window, dtype=np.float64)            # 0 = oldest … window-1 = newest
    w = np.exp(-((j - m) ** 2) / (2.0 * s * s))
    w /= w.sum()

    # Sliding dot product: each output is the weighted sum of the trailing `window` values.
    out = np.full(n, np.nan, dtype=np.float64)
    windows = np.lib.stride_tricks.sliding_window_view(a, window)   # (n-window+1, window), oldest→newest
    out[window - 1:] = windows @ w
    return pd.Series(out, index=idx) if idx is not None else out


# ══════════════════════════════════════════════════════════════════════════════
# v2.0 MATHEMATICAL PRIMITIVES
# ══════════════════════════════════════════════════════════════════════════════
#
# Design principle: every function has exactly ONE callsite and ONE job.
#
#   Function                        → Used in                   → Purpose
#   ─────────────────────────────────────────────────────────────────────────
#   exponential_decay_weights       → correlations              → recency weighting
#   weighted_spearman               → correlations              → robust rank correlation
#   shannon_entropy                 → variable weighting        → penalize noisy variables
#   adaptive_percentile             → mood scoring              → decay-weighted CDF
#   kalman_filter_1d                → mood smoothing            → adaptive noise filtering
#   rolling_hurst                   → diagnostics (output only) → trending vs reverting
#   rolling_entropy                 → diagnostics (output only) → market disorder
#   detect_regime_transitions       → regime diagnostics        → quadrant classification
# ══════════════════════════════════════════════════════════════════════════════

def exponential_decay_weights(n, half_life):
    """
    Generate exponential decay weights for n observations.
    w_i = exp(-λ * i), λ = ln(2) / half_life.
    Most recent observation has weight 1.0, oldest decays toward 0.
    
    Used in: calculate_anchor_correlations (Layer 1)
    """
    if n <= 0:
        return np.array([])
    lam = np.log(2) / max(half_life, 1)
    indices = np.arange(n - 1, -1, -1, dtype=np.float64)
    weights = np.exp(-lam * indices)
    return weights / weights.sum()

def weighted_spearman(x, y, weights):
    """
    Exponential-decay-weighted Spearman rank correlation.
    Computes weighted Pearson on ranks — preserves rank-robustness
    while adding recency weighting.
    
    Why Spearman over Pearson:
      - Robust to outliers (rank-based, one extreme day doesn't dominate)
      - Captures monotonic nonlinear relationships (PE compression, yield inversions)
      - Invariant to marginal distribution shape
    
    Used in: calculate_anchor_correlations (Layer 1)
    """
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 3:
        return 0.0
    x, y, w = x[valid], y[valid], weights[valid]
    
    def _rank(arr):
        sorter = np.argsort(arr)
        inv = np.empty(sorter.size, dtype=np.intp)
        inv[sorter] = np.arange(sorter.size, dtype=np.intp)
        
        arr_sorted = arr[sorter]
        obs = np.r_[True, arr_sorted[1:] != arr_sorted[:-1]]
        
        tie_indices = np.nonzero(obs)[0]
        if len(tie_indices) == len(arr):
            # Fast path: No ties, return standard ordinal rank
            return inv.astype(np.float64) + 1.0
            
        # Exact average-tie rank computation (fully C-vectorised)
        dense = np.cumsum(obs) - 1
        tie_counts = np.diff(np.r_[tie_indices, len(arr)])
        avg_ranks = tie_indices + (tie_counts + 1) / 2.0
        
        ranks_sorted = avg_ranks[dense]
        return ranks_sorted[inv]
    
    rx, ry = _rank(x), _rank(y)
    w_sum = w.sum()
    if w_sum == 0:
        return 0.0
    w_norm = w / w_sum
    
    mean_rx = np.sum(w_norm * rx)
    mean_ry = np.sum(w_norm * ry)
    
    cov_xy = np.sum(w_norm * (rx - mean_rx) * (ry - mean_ry))
    var_x = np.sum(w_norm * (rx - mean_rx) ** 2)
    var_y = np.sum(w_norm * (ry - mean_ry) ** 2)
    
    denom = np.sqrt(var_x * var_y)
    if denom < 1e-12:
        return 0.0
    return np.clip(cov_xy / denom, -1.0, 1.0)

def shannon_entropy(values, n_bins=20):
    """
    Shannon entropy H = -Σ p_i * log₂(p_i), normalized to [0, 1],
    with Miller-Madow bias correction: H_corrected = H_naive + (k-1)/(2·n·ln2)
    where k = number of non-empty bins, n = sample size.

    Beirlant et al. (1997) show the naive histogram plug-in estimator is biased
    by O(k/n); the Miller (1955) correction removes the first-order term.

    Bin count selection: Freedman-Diaconis rule (bin_width = 2·IQR·n^{-1/3}),
    floored at 5 and capped at n_bins to avoid overfitting on small samples.

    Used in: calculate_historical_mood → _build_weights (Layer 2)
    """
    clean = values[np.isfinite(values)]
    n_obs = len(clean)
    if n_obs < 5:
        return 0.5
    # Freedman-Diaconis bin-width: 2 × IQR × n^{-1/3}
    q75, q25 = np.percentile(clean, [75, 25])
    iqr = q75 - q25
    data_range = clean.max() - clean.min()
    if iqr > 1e-12 and data_range > 1e-12:
        fd_width = 2.0 * iqr * (n_obs ** (-1.0 / 3.0))
        fd_bins = int(np.ceil(data_range / fd_width))
    else:
        fd_bins = int(np.sqrt(n_obs))
    adaptive_bins = max(5, min(n_bins, fd_bins))
    counts, _ = np.histogram(clean, bins=adaptive_bins)
    probs = counts / counts.sum()
    non_empty = probs[probs > 0]
    if len(non_empty) <= 1:
        return 0.0
    h_naive = -np.sum(non_empty * np.log2(non_empty))
    # Miller-Madow first-order bias correction
    k = len(non_empty)
    h_corrected = h_naive + (k - 1) / (2.0 * n_obs * np.log(2))
    h_max = np.log2(adaptive_bins)
    return np.clip(h_corrected / h_max, 0.0, 1.0) if h_max > 0 else 0.0

class _FenwickTree:
    """Binary-indexed tree over value ranks, holding decayed observation mass.

    Supports O(log N) point-update and prefix-sum, plus an O(N) rescale used
    to keep the exponentially growing mass representable in float64.
    """

    __slots__ = ("_n", "_t")

    def __init__(self, n: int) -> None:
        self._n = n
        self._t = np.zeros(n + 1, dtype=np.float64)

    def add(self, i: int, value: float) -> None:
        """Add ``value`` at 1-based index ``i``."""
        t, n = self._t, self._n
        while i <= n:
            t[i] += value
            i += i & (-i)

    def prefix(self, i: int) -> float:
        """Sum over 1-based indices [1, i]."""
        t, s = self._t, 0.0
        while i > 0:
            s += t[i]
            i -= i & (-i)
        return s

    def rescale(self, factor: float) -> None:
        """Divide every stored mass by ``factor`` (the tree is linear)."""
        self._t /= factor


def adaptive_percentile(series, half_life=252):
    """
    Exponential-decay-weighted empirical CDF — O(N log N).

    For each time t the percentile of x_t is

        P(t) = Σ_{i≤t} w_i · 1(x_i ≤ x_t) / Σ_{i≤t} w_i,   w_i = exp(-λ(t-i))

    Implementation. Writing w_i = exp(-λt)·exp(λi), the exp(-λt) factor is
    common to numerator and denominator and cancels. What remains is a
    prefix-sum over value rank of the mass exp(λi), which a Fenwick tree
    answers in O(log N) per step — O(N log N) overall.

    The previous implementation re-derived the full decay vector at every
    step (O(N) per step, O(N²) overall) and was the single largest cost in
    the engine: ~436 ms at N=4000 versus ~9 ms here.

    exp(λi) grows without bound, so the tree is rescaled whenever the running
    total exceeds ``_RESCALE_AT``; because the tree is linear in its stored
    values, an elementwise divide is exact.

    Ties are handled by ranking against the sorted unique values with
    ``side='right'``, which counts every observation ≤ x_t.

    Used in: calculate_historical_mood (Layer 3)
    """
    values = np.asarray(series, dtype=np.float64)
    n = len(values)
    if n == 0:
        return np.array([])

    valid = np.isfinite(values)
    if not np.any(valid):
        return np.full(n, 0.5)

    lam = np.log(2) / max(half_life, 1)

    # Rank space: 1-based index of each value among the sorted unique values.
    uniques = np.unique(values[valid])
    ranks = np.searchsorted(uniques, values, side="right")  # 0 for NaN-ish lows
    n_ranks = len(uniques)

    tree = _FenwickTree(n_ranks)
    result = np.full(n, np.nan)

    total = 0.0
    _RESCALE_AT = 1e150
    log_scale = 0.0   # accumulated log of the rescale factors already applied

    for t in range(n):
        if not valid[t]:
            continue

        # Mass of this observation in the shifted frame.
        mass = np.exp(lam * t - log_scale)
        if not np.isfinite(mass):
            # Frame has drifted too far; re-anchor on the current step.
            shift = lam * t - log_scale
            tree.rescale(np.exp(shift))
            total /= np.exp(shift)
            log_scale += shift
            mass = 1.0

        tree.add(int(ranks[t]), mass)
        total += mass

        if total <= 0.0:
            continue
        # Clip to [0, 1]: the Fenwick prefix and the running total accumulate
        # in different orders, so their ratio can overshoot the closed unit
        # interval by an ulp or two. A percentile outside [0, 1] would flow
        # straight into the (1 - 2*pct) mapping in Layer 3.
        result[t] = min(max(tree.prefix(int(ranks[t])) / total, 0.0), 1.0)

        if total > _RESCALE_AT:
            tree.rescale(_RESCALE_AT)
            total /= _RESCALE_AT
            log_scale += np.log(_RESCALE_AT)

    return pd.Series(result).ffill().fillna(0.5).values

def kalman_filter_1d(
    observations: np.ndarray | pd.Series,
    process_var: float | None = None,
    measurement_var: float | None = None,
    half_life: int = KALMAN_HALF_LIFE,
) -> tuple[np.ndarray, np.ndarray]:
    """
    1D Fading Memory Kalman Filter (Sorenson & Sacks).

    Uses an exponential fading factor to discount past data,
    preventing filter divergence in non-stationary regimes.

    Returns:
        filtered_state: Smoothed state estimates for each observation.
        estimate_variances: Posterior variance estimates (used for confidence bands).
    """
    obs = np.asarray(observations, dtype=np.float64)
    n = len(obs)
    if n == 0:
        return np.array([]), np.array([])
    
    # Causal noise estimation flags
    auto_process = process_var is None
    auto_measure = measurement_var is None
    
    s_obs = pd.Series(obs)
    
    # O(N) Causal variance estimations with burn-in bootstrap. The bootstrap
    # reads ahead, but only to row 50 at most, and the engine flags at least that
    # many rows Is_Warmup: no scored row depends on anything after it.
    # Harvey (1990): early expanding variance estimates are unreliable;
    # bootstrap the first BURN_IN observations from the first stable window.
    _BURN_IN = min(50, n // 4) if n > 20 else 1
    if auto_measure:
        m_vars = s_obs.expanding().var().fillna(1.0).values * 0.5
        m_vars = np.maximum(m_vars, 1e-8)
        if _BURN_IN > 1 and n > _BURN_IN:
            m_vars[:_BURN_IN] = m_vars[_BURN_IN]
    else:
        m_vars = np.full(n, measurement_var)

    if auto_process:
        p_vars = s_obs.diff().expanding().var().fillna(1e-3).values * 0.1
        p_vars = np.maximum(p_vars, 1e-8)
        if _BURN_IN > 1 and n > _BURN_IN:
            p_vars[:_BURN_IN] = p_vars[_BURN_IN]
    else:
        p_vars = np.full(n, process_var)
        
    state = obs[0] if np.isfinite(obs[0]) else 0.0
    estimate_var = m_vars[0]
    
    filtered = np.zeros(n)
    variances = np.zeros(n)
    filtered[0] = state
    variances[0] = estimate_var

    # Sorenson & Sacks Fading Memory parameter
    lam = np.log(2) / max(half_life, 1)
    alpha_sq = np.exp(2 * lam)  # Fading factor > 1

    for i in range(1, n):
        # Fading memory predict step
        pred_var = alpha_sq * estimate_var + p_vars[i]

        if np.isfinite(obs[i]):
            # Update step
            K = pred_var / (pred_var + m_vars[i])
            state = state + K * (obs[i] - state)
            estimate_var = (1 - K) * pred_var
        else:
            estimate_var = pred_var

        filtered[i] = state
        variances[i] = estimate_var

    return filtered, variances

def _hurst_dfa(series, max_lag=None):
    """
    Hurst exponent via Detrended Fluctuation Analysis (DFA-1).
    H > 0.5 → persistent (trending), H < 0.5 → anti-persistent (mean-reverting).

    DFA is more robust than R/S for short series and correctly distinguishes
    long-range dependence from short-range ARMA effects.
    Reference: Peng et al. (1994), "Mosaic organization of DNA nucleotides."
               Weron (2002) shows DFA outperforms R/S for n < 256.

    Internal helper for rolling_hurst.
    """
    ts = np.asarray(series, dtype=np.float64)
    ts = ts[np.isfinite(ts)]
    n = len(ts)
    if n < 20:
        return 0.5

    # Integrated profile: cumulative deviation from mean
    profile = np.cumsum(ts - ts.mean())

    min_scale = 10
    if max_lag is None:
        max_lag = min(n // 4, 200)
    if max_lag <= min_scale:
        return 0.5

    scales = np.unique(np.logspace(
        np.log10(min_scale), np.log10(max_lag), num=20,
    ).astype(int))
    scales = scales[(scales >= min_scale) & (scales <= max_lag)]

    if len(scales) < 3:
        return 0.5

    flucts = []
    for s in scales:
        n_seg = n // s
        if n_seg < 4:
            continue
        # Non-overlapping segments
        segments = profile[:n_seg * s].reshape(n_seg, s)

        # Vectorised linear detrend across all segments
        x = np.arange(s, dtype=np.float64)
        x_mean = x.mean()
        x_var = np.sum((x - x_mean) ** 2)
        if x_var < 1e-12:
            continue

        seg_means = segments.mean(axis=1, keepdims=True)
        slopes = np.sum((segments - seg_means) * (x - x_mean), axis=1) / x_var
        intercepts = seg_means.ravel() - slopes * x_mean

        trends = intercepts[:, None] + slopes[:, None] * x[None, :]
        residuals = segments - trends

        fluct = np.sqrt(np.mean(residuals ** 2))
        if fluct > 1e-12:
            flucts.append((s, fluct))

    if len(flucts) < 3:
        return 0.5

    log_s = np.log(np.array([f[0] for f in flucts], dtype=np.float64))
    log_f = np.log(np.array([f[1] for f in flucts], dtype=np.float64))

    valid = np.isfinite(log_s) & np.isfinite(log_f)
    if valid.sum() < 3:
        return 0.5
    log_s, log_f = log_s[valid], log_f[valid]
    mean_x, mean_y = log_s.mean(), log_f.mean()
    var_x = np.sum((log_s - mean_x) ** 2)
    H = np.sum((log_s - mean_x) * (log_f - mean_y)) / var_x if var_x > 1e-12 else 0.5
    return np.clip(H, 0.01, 0.99)

def rolling_hurst(series, window=90, step=5):
    """
    Rolling Hurst exponent via DFA. Computed every `step` points, forward-filled.
    Uses a sentinel to distinguish "not yet computed" from a legitimate H=0.5 estimate.
    Used in: calculate_historical_mood → diagnostics output
    """
    values = np.asarray(series, dtype=np.float64)
    n = len(values)
    _SENTINEL = -1.0  # impossible Hurst value — marks "not yet computed"
    result = np.full(n, _SENTINEL)
    for i in range(window, n, step):
        result[i] = _hurst_dfa(values[i - window:i])
    # Forward-fill only sentinel gaps (preserves legitimate H=0.5 estimates)
    for i in range(1, n):
        if result[i] == _SENTINEL and result[i - 1] != _SENTINEL:
            result[i] = result[i - 1]
    # Replace any remaining sentinels (before first computation) with 0.5
    result[result == _SENTINEL] = 0.5
    return result

def rolling_entropy(series, window=60, n_bins=15):
    """
    Rolling Shannon entropy of a series. Normalized to [0, 1].
    Used in: calculate_historical_mood → diagnostics output
    """
    from numpy.lib.stride_tricks import sliding_window_view
    
    values = series.values if hasattr(series, 'values') else np.asarray(series, dtype=np.float64)
    n = len(values)
    result = np.full(n, 0.5)
    if n < 5:
        return result
        
    if n >= window:
        # sliding_window_view on full array: windows[i] = values[i:i+window]
        # result[i+window-1] = entropy of values[i:i+window] (aligned to window end)
        windows = sliding_window_view(values, window)
        result[window - 1:window - 1 + len(windows)] = [shannon_entropy(w, n_bins) for w in windows]

    for i in range(5, min(window - 1, n)):
        result[i] = shannon_entropy(values[:i + 1], n_bins)
        
    return result

def regime_axes(hurst_values, entropy_values, window: int = REGIME_SMOOTH) -> pd.DataFrame:
    """The two regime axes, smoothed, and the expanding median each is split at.

    One definition for the quadrant label and for the cards that show its two
    halves, so a card can never call a day trending that the label calls choppy.
    Both medians are causal: they use rows up to and including each row.
    """
    h = pd.Series(np.asarray(hurst_values, dtype=np.float64)).rolling(window, min_periods=1).mean()
    s = pd.Series(np.asarray(entropy_values, dtype=np.float64)).rolling(window, min_periods=1).mean()
    return pd.DataFrame({
        "Hurst_Level": h, "Hurst_Median": h.expanding(min_periods=1).median(),
        "Entropy_Level": s, "Entropy_Median": s.expanding(min_periods=1).median(),
    })


def detect_regime_transitions(
    hurst_values,
    entropy_values,
    window: int = REGIME_SMOOTH,
    min_history: int = REGIME_MIN_HISTORY,
):
    """
    Classify each observation into a Hurst x entropy quadrant.

        High H, Low S  -> Trending
        High H, High S -> Volatile Trend
        Low  H, Low S  -> Mean-Reverting
        Low  H, High S -> Choppy

    Thresholds are ADAPTIVE and CAUSAL.

    Both axes are split at their own *expanding* median rather than at a
    fixed constant. Two reasons:

      1. The theoretical H = 0.5 random-walk boundary does not apply here.
         Hurst is measured on the mood score, which is a smoothed composite
         of percentiles — empirically ~84% of observations sit above 0.5 and
         the upper quartile pins to the 0.99 clip, so a 0.5 split assigns
         nearly everything to "trending" and the four quadrants collapse to
         one. Entropy is similarly compressed (interquartile range ~0.89 to
         ~0.96).

      2. The previous implementation used the median of the *whole* series,
         which meant the regime label at time t depended on data from after
         t. The expanding median uses only observations up to and including
         t, so labels are reproducible and never revised by future data.

    Labels are therefore RELATIVE: "Trending" means persistent relative to
    this series' own history, not H > 0.5 in the absolute sense.

    Until ``min_history`` observations are available the classification is
    withheld ('Unknown') rather than guessed from a handful of points.

    Returns: (array of regime labels, list of transition records)
    """
    h = np.asarray(hurst_values, dtype=np.float64)
    s = np.asarray(entropy_values, dtype=np.float64)
    n = len(h)

    if n < max(window * 2, 4):
        return np.full(n, 'Unknown', dtype=object), []

    # Smoothed so single-point jitter doesn't trigger a transition; the
    # thresholds are causal and self-calibrating.
    axes = regime_axes(h, s, window)
    h_arr, h_thresh = axes["Hurst_Level"].to_numpy(), axes["Hurst_Median"].to_numpy()
    s_arr, s_thresh = axes["Entropy_Level"].to_numpy(), axes["Entropy_Median"].to_numpy()

    trending = h_arr > h_thresh
    ordered  = s_arr < s_thresh

    regimes = np.where(
        trending,
        np.where(ordered, 'Trending', 'Volatile Trend'),
        np.where(ordered, 'Mean-Reverting', 'Choppy'),
    ).astype(object)

    # Withhold a verdict until the adaptive thresholds have enough support.
    warm = min(min_history, n)
    regimes[:warm] = 'Unknown'

    # Transition records (a change of quadrant between consecutive points).
    major_pairs = {
        ('Trending', 'Choppy'), ('Choppy', 'Trending'),
        ('Trending', 'Mean-Reverting'), ('Mean-Reverting', 'Trending'),
    }
    transitions = []
    for i in range(1, n):
        prev, curr = regimes[i - 1], regimes[i]
        if prev == curr or 'Unknown' in (prev, curr):
            continue
        transitions.append({
            'index': i,
            'from': prev,
            'to': curr,
            'major': (prev, curr) in major_pairs,
            'hurst': float(h_arr[i]),
            'entropy': float(s_arr[i]),
        })

    return regimes, transitions

# ══════════════════════════════════════════════════════════════════════════════
# DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════

class SheetError(RuntimeError):
    """The sheet could not be loaded.

    ``str()`` is written for the reader and safe to show; ``detail`` is for the
    console only, because a request error quotes the URL.
    """

    def __init__(self, message: str, detail: str = "") -> None:
        super().__init__(message)
        self.detail = detail


def _redact(exc) -> str:
    """An exception's text without the sheet ID a request error's URL carries."""
    text = str(exc)
    return text.replace(SHEET_ID, "<sheet-id>") if SHEET_ID else text


def _fetch_sheet_csv(max_retries: int = 3) -> str:
    """
    Fetch the Google Sheet as CSV via the Google Visualization API.

    Uses the /gviz/tq?tqx=out:csv endpoint — no OAuth/service account needed.
    The sheet must be set to "Anyone with the link can view" in sharing settings.

    Retries with exponential backoff on transient network failures.
    """
    if not SHEET_ID or not SHEET_GID:
        raise SheetError(
            "ARTHAGATI_SHEET_ID and ARTHAGATI_SHEET_GID are not set. Set them to the "
            "spreadsheet and worksheet IDs from the sheet's URL, then restart."
        )

    url = f"https://docs.google.com/spreadsheets/d/{SHEET_ID}/gviz/tq?tqx=out:csv&gid={SHEET_GID}"

    last_exception = None
    for attempt in range(max_retries):
        try:
            resp = requests.get(url, timeout=60)
            resp.raise_for_status()
            return resp.text
        except requests.exceptions.Timeout as e:
            last_exception = e
            if attempt < max_retries - 1:
                wait_time = 2 ** attempt * 2
                console.warning(
                    f"Sheets request timed out (attempt {attempt + 1}/{max_retries}) — retrying in {wait_time}s"
                )
                time.sleep(wait_time)
            else:
                console.error(f"Sheets request failed after {max_retries} attempts: {_redact(e)}")
        except requests.exceptions.RequestException as e:
            last_exception = e
            if attempt < max_retries - 1:
                wait_time = 2 ** attempt * 2
                console.warning(
                    f"Sheets request failed (attempt {attempt + 1}/{max_retries}) — retrying in {wait_time}s"
                )
                time.sleep(wait_time)
            else:
                console.error(f"Sheets request failed after {max_retries} attempts: {_redact(e)}")

    raise SheetError(
        "Google Sheets did not return the data. This is usually brief.",
        detail=f"after {max_retries} attempts: {_redact(last_exception)}",
    )


def parse_sheet(csv_text: str) -> pd.DataFrame:
    """Turn the sheet's CSV into the frame the engine runs on.

    The order of the steps is what keeps it causal. Rows that are not trading
    days go first (no readable DATE, or no NIFTY close: a sheet pre-filled with
    future dates has plenty), then the frame is sorted and one row kept per
    date, and only then are gaps carried forward. Filling first would carry a
    descending sheet's LATER values back into earlier rows, and would give a
    blank future row yesterday's close, making a trading day of it.

    Raises ``SheetError`` when the result could not support a run.
    """
    try:
        df = pd.read_csv(StringIO(csv_text), dtype=str)
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise SheetError("The sheet came back empty or is not a table.", detail=str(exc)) from exc

    # Normalise column names: strip whitespace, drop unnamed padding columns
    df.columns = [c.strip() for c in df.columns]
    df = df[[c for c in df.columns if not c.startswith('Unnamed')]]

    absent = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if absent:
        raise SheetError(
            f"The sheet has no {' or '.join(absent)} column. The score is anchored to PE and "
            "tested on NIFTY, so both are required, with a DATE. Check the header row, and "
            "that the link in \"General access\" is set to Viewer.")

    # Columns the schema knows but this sheet lacks: said, never fabricated.
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        console.issue("SCHEMA", "parse_sheet",
                      f"{len(missing)} expected column(s) absent: {', '.join(missing)}")

    df['DATE'] = pd.to_datetime(df['DATE'], format='%d/%m/%Y', errors='coerce')
    non_date_cols = [c for c in df.columns if c != 'DATE']
    df[non_date_cols] = df[non_date_cols].apply(pd.to_numeric, errors='coerce')

    n_sheet = len(df)
    df = df[df['DATE'].notna() & (df['NIFTY'] > 0)]
    n_days = len(df)
    # The later row of a repeated date is the correction.
    df = (df.sort_values('DATE', kind='stable')
            .drop_duplicates('DATE', keep='last')
            .reset_index(drop=True))
    if n_sheet != len(df):
        console.detail(f"Dropped {n_sheet - n_days} row(s) without a date or a NIFTY close, "
                       f"{n_days - len(df)} repeated date(s)")
    if df.empty:
        raise SheetError("No row in the sheet has both a readable DATE (dd/mm/yyyy) and a NIFTY close.")
    if not df['NIFTY50_PE'].gt(0).any():
        raise SheetError("The sheet's NIFTY50_PE column is empty, so there is no anchor to score against.")

    # Forward-fill only, on sorted rows: rates and ratios persist until the next
    # print. A back-fill would leak the future. Series starts stay NaN, and
    # every primitive downstream guards on isfinite. NIFTY has no gaps left.
    fill = [c for c in non_date_cols if c != 'NIFTY']
    df[fill] = df[fill].ffill()

    core = ['DATE', 'NIFTY']
    df = df[core + [c for c in df.columns if c not in core]].copy()

    # EY = 100 / PE where the sheet omits it or holds a constant. Unknown where
    # PE is: a zero would read as the most expensive day in the history.
    if 'NIFTY50_EY' not in df.columns or df['NIFTY50_EY'].nunique() <= 1:
        df['NIFTY50_EY'] = 100.0 / df['NIFTY50_PE'].where(df['NIFTY50_PE'] > 0)
        console.detail("NIFTY50_EY absent or constant — derived from PE (EY = 1/PE × 100)")

    # Yield-curve term spreads (10Y − 2Y). Positive = normal curve, negative = inverted.
    for prefix in ('IN', 'US'):
        long_, short = f'{prefix}10Y', f'{prefix}02Y'
        df[f'{prefix}_TERM_SPREAD'] = (df[long_] - df[short]
                                       if long_ in df.columns and short in df.columns else 0.0)
    return df


@st.cache_data(ttl=DATA_TTL, show_spinner=False)
def load_data() -> pd.DataFrame:
    """Fetch the sheet and parse it.

    Failures are RAISED, never returned: ``st.cache_data`` stores what a
    function returns, and a returned None kept every session on the failure
    screen for DATA_TTL after an outage of seconds. It does not store errors,
    so the next rerun tries again.
    """
    start_time = time.time()
    df = parse_sheet(_fetch_sheet_csv())
    console.detail(
        f"Parsed {len(df):,} rows × {len(df.columns)} cols  ·  "
        f"{df['DATE'].iloc[0]:%Y-%m-%d} → {df['DATE'].iloc[-1]:%Y-%m-%d}  ·  "
        f"{time.time() - start_time:.2f}s"
    )
    return df

# ══════════════════════════════════════════════════════════════════════════════
# MOOD SCORE CALCULATION
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_data(max_entries=5, show_spinner=False)
def calculate_anchor_correlations(df, anchor, dependent_vars=None):
    """
    Layer 1: Exponential-decay-weighted Spearman rank correlations.
    
    Half-life ~504 days (~2 trading years). This means:
    - Data from 2 years ago has half the weight of today
    - Data from 4 years ago has 1/4 the weight
    - Very old regimes fade naturally without being discarded
    """
    if dependent_vars is None:
        dependent_vars = DEPENDENT_VARS
    cols_to_check = [col for col in dependent_vars if col in df.columns]
    
    if anchor not in df.columns or not cols_to_check:
        return pd.DataFrame(columns=['variable', 'correlation', 'strength', 'type'])
    
    analysis_df = df[[anchor] + cols_to_check].select_dtypes(include=[np.number])
    if anchor not in analysis_df.columns:
        return pd.DataFrame(columns=['variable', 'correlation', 'strength', 'type'])
    
    anchor_vals = analysis_df[anchor].values
    n = len(anchor_vals)
    half_life = min(CORR_HALF_LIFE, n // 2) if n > 20 else max(n // 2, 5)
    weights = exponential_decay_weights(n, half_life)
    
    correlations = []
    for var in cols_to_check:
        if var == anchor or var not in analysis_df.columns:
            continue
        corr = weighted_spearman(anchor_vals, analysis_df[var].values, weights)
        if not np.isfinite(corr):
            corr = 0.0
        abs_corr = abs(corr)
        strength = ('Strong' if abs_corr >= 0.7 else
                   'Moderate' if abs_corr >= 0.5 else
                   'Weak' if abs_corr >= 0.3 else 'Very weak')
        correlations.append({
            'variable': var, 'correlation': corr,
            'strength': strength, 'type': 'positive' if corr > 0 else 'negative'
        })
    
    return pd.DataFrame(correlations)

def _ou_rescale(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Layer 4: the raw score against its own expanding history, then against an expanding OU fit.

    Works along the last axis, so the engine and the random markets it is tested against share it.
    Returns (score on ±100, theta, mu, sigma), each as it stood on its own row.
    """
    n = raw.shape[-1]
    # Expanding z-score to get rough scale
    counts = np.arange(1, n + 1)
    cum_sum = np.cumsum(raw, axis=-1)
    expanding_mean = cum_sum / counts

    cum_sq_sum = np.cumsum(raw ** 2, axis=-1)
    var_expanding = (cum_sq_sum - (cum_sum ** 2) / counts) / np.maximum(counts - 1, 1)
    expanding_std = np.maximum(np.sqrt(np.maximum(var_expanding, 0)), 1e-6)
    expanding_std[..., 0] = 1.0

    rough_scaled = (raw - expanding_mean) / expanding_std

    # Vectorised Expanding OU Estimation with bias correction.
    #
    # H2 Fix: The previous algebraic expanding RSS (cumsum(y²) + n·a² + ...)
    # is only correct when (a, b) are constant; with per-step expanding estimates
    # that change at every index, the cross-terms are inconsistent.
    #
    # Correct approach: compute the per-observation residual e²_i = (y_i − a_i − b_i·x_i)²
    # using the current expanding (a, b) at each step, then EMA-smooth these squared
    # residuals for a stable variance estimate.
    ou_thetas = np.full(raw.shape, 0.05)
    ou_mus = np.zeros(raw.shape)
    ou_sigmas = np.ones(raw.shape)

    x_ou = rough_scaled[..., :-1]
    y_ou = rough_scaled[..., 1:]
    n_points = np.arange(1, n)

    sum_x = np.cumsum(x_ou, axis=-1)
    sum_y = np.cumsum(y_ou, axis=-1)
    sum_x2 = np.cumsum(x_ou ** 2, axis=-1)
    sum_xy = np.cumsum(x_ou * y_ou, axis=-1)

    mean_x_ou = sum_x / n_points
    mean_y_ou = sum_y / n_points

    var_x_ou = sum_x2 - (sum_x ** 2) / n_points
    cov_xy_ou = sum_xy - (sum_x * sum_y) / n_points

    var_x_safe = np.where(var_x_ou < 1e-12, 1e-12, var_x_ou)
    b_hat = cov_xy_ou / var_x_safe

    # Kendall-Marriott-Pope first-order bias correction (vectorised)
    b = b_hat + (1.0 + 3.0 * b_hat) / np.maximum(n_points, 1)
    b = np.clip(b, 1e-6, 1.0 - 1e-6)

    a_ou = mean_y_ou - b * mean_x_ou

    theta_vals = np.clip(-np.log(b), 1e-4, 10.0)
    mu_vals = a_ou / (1.0 - b)

    # Per-observation residuals using the current expanding (a, b) at each step.
    # e²_i = (y_i − a_i − b_i·x_i)² — each residual uses the correct parameters.
    per_residual_sq = (y_ou - a_ou - b * x_ou) ** 2
    # Expanding mean of squared residuals (correct RSS regardless of how a,b vary)
    var_eps = np.maximum(np.cumsum(per_residual_sq, axis=-1) / n_points, 0)

    denom_ou = np.maximum(1.0 - b ** 2, 1e-12)
    sigma_sq = np.where((1.0 - b ** 2) > 1e-12, 2.0 * theta_vals * var_eps / denom_ou, var_eps)
    sigma_vals = np.sqrt(np.maximum(sigma_sq, 1e-12))

    first = 50          # rows of fit before it replaces the defaults
    ou_thetas[..., first:] = theta_vals[..., first - 1:]
    ou_mus[..., first:] = mu_vals[..., first - 1:]
    ou_sigmas[..., first:] = sigma_vals[..., first - 1:]

    t_std = np.maximum(ou_sigmas / np.sqrt(2.0 * np.maximum(ou_thetas, 1e-4)), 1e-6)
    mood_scores = np.clip((rough_scaled - ou_mus) / t_std * MOOD_SCALE, -100, 100)
    return mood_scores, ou_thetas, ou_mus, ou_sigmas


#: Weight blending between checkpoints: about two rebalance periods to converge.
_BLEND_ALPHA = 1.0 - np.exp(-np.log(2) / 2.0)


def _checkpoints(n: int) -> tuple[int, list[int]]:
    """(warm-up length, the rows at which correlations and entropy are re-estimated)."""
    min_warmup = min(CORR_MIN_WARMUP, n // 2) if n > 50 else max(n // 3, 10)
    rebal = max(min(CORR_REBALANCE_PERIOD, max((n - min_warmup) // 3, 1)), 1)
    checkpoints = list(range(min_warmup, n, rebal))
    if not checkpoints or checkpoints[-1] != n - 1:
        checkpoints.append(n - 1)
    return min_warmup, checkpoints


def _calculate_historical_mood_impl(df, dependent_vars=None):
    """
    v2.3 Mood Score Engine — 5-layer architecture with walk-forward weights.

    Fixes vs v2.2:
      - Layers 1+2 now use EXPANDING-WINDOW correlations and entropy at periodic
        checkpoints (CORR_REBALANCE_PERIOD), eliminating look-ahead bias.
      - Layer 3 percentile semantics corrected: adjustments are symmetric [-1,+1]
        around zero (was [0,+1], creating asymmetric bearish/bullish capacity).
      - Layer 4 OU bias correction applied (Kendall-Marriott-Pope on AR(1) coef).
      - Layer 5 Kalman uses its own half-life (KALMAN_HALF_LIFE), decoupled from PCT.

    Diagnostics (output-only, do NOT modify the score):
      Hurst exponent (DFA), market entropy, OU half-life
    """
    if dependent_vars is None:
        dependent_vars = DEPENDENT_VARS
    start_time = time.time()

    if 'DATE' not in df.columns or 'NIFTY50_PE' not in df.columns or 'NIFTY50_EY' not in df.columns:
        console.failure(
            "Mood engine",
            "required anchor columns missing — sheet must contain DATE, NIFTY50_PE, NIFTY50_EY",
        )
        return pd.DataFrame(columns=['DATE', 'Mood_Score', 'Mood', 'Smoothed_Mood_Score', 'Mood_Volatility'])

    n = len(df)
    vars_to_check = [col for col in dependent_vars
                     if col in df.columns and col not in NON_PREDICTOR_COLS]

    # ── Layer 3 (computed first): Adaptive Percentiles ────────────────
    # These are already expanding-window (no look-ahead).
    pct_hl = min(PCT_HALF_LIFE, n // 2) if n > 20 else max(n // 2, 5)

    pe_percentiles = adaptive_percentile(df['NIFTY50_PE'].values, half_life=pct_hl)
    ey_percentiles = adaptive_percentile(df['NIFTY50_EY'].values, half_life=pct_hl)

    var_percentiles = {}
    for var in vars_to_check:
        var_percentiles[var] = adaptive_percentile(df[var].values, half_life=pct_hl)

    # ── Layers 1+2: Walk-Forward Correlations & Entropy ───────────────
    # At each checkpoint, compute expanding Spearman correlations and expanding
    # entropy using ONLY data available up to that point — no look-ahead.
    anchor_pe = df['NIFTY50_PE'].values
    anchor_ey = df['NIFTY50_EY'].values

    min_warmup, checkpoints = _checkpoints(n)

    # Pre-compute first differences for the expanding entropy estimate.
    #
    # These used to be relative changes (diff / |prev|). Several predictors
    # cross zero — both term spreads by construction, plus PE_DEV / EY_DEV —
    # and a denominator near zero produced returns of several hundred x. A
    # single such spike dominates the Freedman-Diaconis bin width and
    # corrupts that variable's entropy weight for the rest of the run.
    #
    # Entropy is estimated from a histogram whose bin width already adapts to
    # the data's scale, so it is invariant to the units of the differenced
    # series. Plain first differences are therefore both safe and sufficient.
    var_returns_all = {}
    for var in vars_to_check:
        vals = df[var].values
        rets = np.empty(len(vals))
        rets[0] = np.nan
        rets[1:] = np.diff(vals)
        rets = np.where(np.isfinite(rets), rets, np.nan)
        var_returns_all[var] = rets

    # Accumulate adjustments and strengths segment-by-segment
    pe_base = 1.0 - 2.0 * pe_percentiles     # High PE → low score (bearish)
    ey_base = 2.0 * ey_percentiles - 1.0      # High EY → high score (bullish)

    pe_adjustments = np.zeros(n)
    ey_adjustments = np.zeros(n)
    pe_strength_arr = np.zeros(n)
    ey_strength_arr = np.zeros(n)

    # Exponential weight blending across checkpoints to smooth discontinuities.
    # At each checkpoint, new weights are blended with previous:
    #   w_eff = α·w_new + (1−α)·w_prev,  α = 1 − exp(−ln(2)/blend_hl)
    # First checkpoint uses α=1 (no prior to blend with).
    _blend_alpha = _BLEND_ALPHA
    prev_pe_w: dict[str, float] = {}
    prev_ey_w: dict[str, float] = {}
    prev_pe_corrs: dict[str, float] = {}
    prev_ey_corrs: dict[str, float] = {}

    for cp_idx, cp in enumerate(checkpoints):
        seg_start = checkpoints[cp_idx - 1] + 1 if cp_idx > 0 else 0
        seg_end = cp + 1

        # CAUSALITY: the statistics applied to a segment must be estimated
        # on data that ends BEFORE the segment begins.
        #
        # This block previously used `cp_n = cp + 1` — data through the END
        # of the very segment being scored — so a score at time t depended
        # on up to CORR_REBALANCE_PERIOD days of its own future. Measured on
        # synthetic data, perturbing only rows after index 300 moved scores
        # inside the untouched prefix by as much as 12.75 points.
        #
        # Segment k now reads its weights from checkpoint k-1. The first
        # segment has no prior checkpoint, so it borrows the first one and
        # is flagged Is_Warmup; those rows are excluded from every
        # evaluation path (validation blocks, backtest, rho scoring).
        cp_n = (checkpoints[cp_idx - 1] + 1) if cp_idx > 0 else (checkpoints[0] + 1)
        cp_half_life = min(CORR_HALF_LIFE, cp_n // 2) if cp_n > 20 else max(cp_n // 2, 5)
        cp_weights = exponential_decay_weights(cp_n, cp_half_life)

        # Expanding correlations and entropy at this checkpoint
        cp_pe_corrs = {}
        cp_ey_corrs = {}
        cp_entropies = {}

        for var in vars_to_check:
            var_vals = df[var].values[:cp_n]

            # Expanding entropy on returns available up to checkpoint
            rets_cp = var_returns_all[var][1:cp_n]
            clean_rets = rets_cp[np.isfinite(rets_cp)]
            cp_entropies[var] = shannon_entropy(clean_rets) if len(clean_rets) > 10 else 0.5

            # Expanding Spearman with PE and EY
            pe_c = weighted_spearman(anchor_pe[:cp_n], var_vals, cp_weights)
            ey_c = weighted_spearman(anchor_ey[:cp_n], var_vals, cp_weights)
            cp_pe_corrs[var] = pe_c if np.isfinite(pe_c) else 0.0
            cp_ey_corrs[var] = ey_c if np.isfinite(ey_c) else 0.0

        # Build raw weights: |corr| × (1 − entropy)
        pe_raw_w, ey_raw_w = {}, {}
        for var in vars_to_check:
            entropy_pen = 1.0 - cp_entropies.get(var, 0.5)
            pe_raw_w[var] = abs(cp_pe_corrs[var]) * max(entropy_pen, 0.1)
            ey_raw_w[var] = abs(cp_ey_corrs[var]) * max(entropy_pen, 0.1)

        pe_total = max(sum(pe_raw_w.values()), 1e-10)
        ey_total = max(sum(ey_raw_w.values()), 1e-10)
        pe_w_new = {k: v / pe_total for k, v in pe_raw_w.items()}
        ey_w_new = {k: v / ey_total for k, v in ey_raw_w.items()}

        # Blend with previous checkpoint weights (first checkpoint: α=1, use raw)
        if prev_pe_w:
            pe_w = {v: _blend_alpha * pe_w_new.get(v, 0.0) + (1.0 - _blend_alpha) * prev_pe_w.get(v, 0.0) for v in vars_to_check}
            ey_w = {v: _blend_alpha * ey_w_new.get(v, 0.0) + (1.0 - _blend_alpha) * prev_ey_w.get(v, 0.0) for v in vars_to_check}
        else:
            pe_w = pe_w_new
            ey_w = ey_w_new
        prev_pe_w = dict(pe_w)
        prev_ey_w = dict(ey_w)

        # Also blend correlations for sign stability
        if prev_pe_corrs:
            blended_pe_corrs = {v: _blend_alpha * cp_pe_corrs.get(v, 0.0) + (1.0 - _blend_alpha) * prev_pe_corrs.get(v, 0.0) for v in vars_to_check}
            blended_ey_corrs = {v: _blend_alpha * cp_ey_corrs.get(v, 0.0) + (1.0 - _blend_alpha) * prev_ey_corrs.get(v, 0.0) for v in vars_to_check}
        else:
            blended_pe_corrs = dict(cp_pe_corrs)
            blended_ey_corrs = dict(cp_ey_corrs)
        prev_pe_corrs = dict(blended_pe_corrs)
        prev_ey_corrs = dict(blended_ey_corrs)

        pe_str = sum(abs(blended_pe_corrs[v]) for v in vars_to_check)
        ey_str = sum(abs(blended_ey_corrs[v]) for v in vars_to_check)

        # Compute adjustments for this segment using blended correlations/weights
        seg_pe = np.zeros(seg_end - seg_start)
        seg_ey = np.zeros(seg_end - seg_start)

        for var in vars_to_check:
            vpct = var_percentiles[var][seg_start:seg_end]

            # FIXED percentile semantics (L1):
            # PE: positive corr + high var_pct → high PE → bearish → push score DOWN
            #     Adjustment = sign × weight × (1 − 2·pct) maps [0,1] → [+1,−1]
            pe_sign = 1.0 if blended_pe_corrs[var] >= 0 else -1.0
            seg_pe += pe_sign * pe_w[var] * (1.0 - 2.0 * vpct)

            # EY: positive corr + high var_pct → high EY → bullish → push score UP
            #     Adjustment = sign × weight × (2·pct − 1) maps [0,1] → [−1,+1]
            ey_sign = 1.0 if blended_ey_corrs[var] >= 0 else -1.0
            seg_ey += ey_sign * ey_w[var] * (2.0 * vpct - 1.0)

        pe_adjustments[seg_start:seg_end] = seg_pe
        ey_adjustments[seg_start:seg_end] = seg_ey
        pe_strength_arr[seg_start:seg_end] = pe_str
        ey_strength_arr[seg_start:seg_end] = ey_str

    pe_scores = np.clip(0.5 * pe_base + 0.5 * pe_adjustments, -1, 1)
    ey_scores = np.clip(0.5 * ey_base + 0.5 * ey_adjustments, -1, 1)

    total_strength = pe_strength_arr + ey_strength_arr
    total_strength = np.where(total_strength > 0, total_strength, 1.0)
    pe_share, ey_share = pe_strength_arr / total_strength, ey_strength_arr / total_strength
    if not vars_to_check:
        # The PE profile: nothing to weight the anchors by, so they share the score
        # equally. Weighted by zero they gave a flat line.
        pe_share = ey_share = np.full(n, 0.5)
    raw_mood = pe_share * pe_scores + ey_share * ey_scores

    # ── Layer 4: OU Normalization ───────────────────────────────────────
    mood_scores, ou_thetas, ou_mus, ou_sigmas = _ou_rescale(raw_mood)

    ou_half_lives = np.log(2) / np.maximum(ou_thetas, 1e-4)
    theta, mu, ou_half_life = ou_thetas[-1], ou_mus[-1], ou_half_lives[-1]

    # ── Layer 5: Kalman Smoothing ───────────────────────────────────────
    smoothed_mood_scores, kalman_variances = kalman_filter_1d(mood_scores)

    # Filter band: ±KALMAN_CI_Z × √variance around the FILTERED score. It is
    # the filter's own uncertainty about its estimate, not an interval that
    # holds 95% of Mood_Score readings (about 88% fall inside).
    kalman_std = np.sqrt(np.maximum(kalman_variances, 0))
    confidence_upper = smoothed_mood_scores + KALMAN_CI_Z * kalman_std
    confidence_lower = smoothed_mood_scores - KALMAN_CI_Z * kalman_std

    # Traditional volatility (backward compatible)
    mood_volatility = pd.Series(mood_scores).rolling(window=30, min_periods=1).std().fillna(0)

    # ── Classification (fixed thresholds — see VISION.md §6 for why) ───
    # Classification bands.
    #
    # Fixed, not adaptive — per VISION.md §6, "Bullish" must mean the same
    # thing today as it did last year. But a fixed band still has to be
    # reachable: at the previous +/-60 outer threshold, twenty years of real
    # NIFTY data (2006-2026, spanning the GFC and the COVID crash) produced
    # ZERO "Very Bearish" readings and only 29 "Very Bullish" days, because
    # the score's actual 1st-99th percentile range is about -49 to +56, not
    # -100 to +100. An extreme label that never fires is not a stable
    # classification, it is a dead one.
    #
    # MOOD_BAND_OUTER sits near the 2nd/98th percentile of the long-run
    # distribution, so all five classes are attainable while the extremes
    # stay genuinely rare.
    moods = np.where(mood_scores > MOOD_BAND_OUTER, 'Very Bullish',
            np.where(mood_scores > MOOD_BAND_INNER, 'Bullish',
            np.where(mood_scores > -MOOD_BAND_INNER, 'Neutral',
            np.where(mood_scores > -MOOD_BAND_OUTER, 'Bearish', 'Very Bearish'))))

    # ── Diagnostics (output-only — do NOT modify scores) ───────────────
    # Mood-domain regime panel: Hurst, entropy, and OU half-life all describe
    # the same series (mood score) over a unified 90d window, so the three
    # readings stay internally consistent. Computing Hurst on price *levels*
    # produces H≈1.0 trivially (integrated random walk) — that's why this
    # operates on mood_scores, which are OU-normalized and stationary.
    # Hurst is measured on mood INCREMENTS, not on the level.
    #
    # DFA applied to a strongly persistent series returns H > 1, which the
    # estimator clips to 0.99. The mood score is exactly that kind of series
    # — a smoothed composite of slow-moving percentiles — so on real data the
    # level-Hurst pinned to the clip on 87% of observations (p5/p50/p95 =
    # 0.77/0.99/0.99) and carried no information at all. Every regime
    # comparison then reduced to `0.99 > 0.99` = False, collapsing 90% of
    # history into the two low-Hurst quadrants.
    #
    # For an integrated series, H(level) = H(increments) + 1, so the
    # increments carry the same information in a range the estimator can
    # actually resolve: on the same data, p5/p50/p95 = 0.24/0.48/0.78 with
    # 0.3% at the clip. The 0.5 boundary recovers its textbook meaning —
    # increments that persist (trending mood) versus increments that reverse.
    mood_increments = np.diff(mood_scores, prepend=mood_scores[0])
    hurst_vals = rolling_hurst(mood_increments, window=REGIME_WINDOW, step=5)
    entropy_vals = rolling_entropy(mood_scores, window=REGIME_WINDOW, n_bins=15)

    # ── Regime Detection ────────────────────────────────────────────────
    regime_labels, regime_transitions = detect_regime_transitions(hurst_vals, entropy_vals)

    result_df = pd.DataFrame({
        'DATE': df['DATE'].values,
        'Mood_Score': mood_scores,
        'Mood': moods,
        'Smoothed_Mood_Score': smoothed_mood_scores,
        'Mood_Volatility': mood_volatility.values,
        'NIFTY': df['NIFTY'].values,
        'AD_RATIO': df['AD_RATIO'].values if 'AD_RATIO' in df.columns else np.ones(n),
        # v2.0 diagnostics
        'Hurst': hurst_vals,
        'Market_Entropy': entropy_vals,
        # The expanding OU fit as it stood on each row, not today's fit on all of them.
        'OU_Half_Life': ou_half_lives,
        'OU_Theta': ou_thetas,
        'OU_Mu': ou_mus,
        # v2.1 additions
        'OU_Sigma': ou_sigmas,
        # Soft-clip: tanh preserves band *width* near the extremes so users
        # still see how uncertain the reading is, unlike a hard clip at ±100
        # which would make the band appear artificially narrow.
        'Confidence_Upper': np.tanh(confidence_upper / 100.0) * 100.0,
        'Confidence_Lower': np.tanh(confidence_lower / 100.0) * 100.0,
        'Regime': regime_labels,
        **{c: v.to_numpy() for c, v in regime_axes(hurst_vals, entropy_vals).items()},
        # True for rows scored with borrowed (non-causal) warm-up statistics.
        # Every evaluation path filters these out; the chart still draws them
        # so the Kalman, WaveTrend and Anumaan chains stay continuous.
        'Is_Warmup': np.arange(n) < min(min_warmup, n),
    })

    if not _CALIBRATION_QUIET:
        console.detail(
            f"Mood engine complete — {n:,} rows in {time.time() - start_time:.2f}s  ·  "
            f"OU: θ={theta:.3f} μ={mu:.2f} t½={ou_half_life:.0f} sessions  ·  "
            f"Hurst={hurst_vals[-1]:.2f} Entropy={entropy_vals[-1]:.2f} Regime={regime_labels[-1]}  ·  "
            f"Walk-forward checkpoints: {len(checkpoints)}"
        )
    return result_df


@st.cache_data(max_entries=5, show_spinner=False)
def calculate_historical_mood(df, dependent_vars=None):
    """Cached public entry — delegates to ``_calculate_historical_mood_impl``.

    The hyperparameters are config.py's; nothing tunes them at runtime.
    """
    return _calculate_historical_mood_impl(df, dependent_vars)


def _percentile_rows(X: np.ndarray, half_life: int) -> tuple[np.ndarray, np.ndarray]:
    """``adaptive_percentile`` on every row of ``X`` at once, and the weight each day's own reading carries.

    One Fenwick tree per row, stepped together. Rows must miss the same days, as the random markets do.
    """
    rows_n, n = X.shape
    valid = np.isfinite(X).all(axis=0)
    order = np.argsort(np.where(valid, X, np.inf), axis=1, kind="stable")
    ranks = np.empty_like(order)
    np.put_along_axis(ranks, order, np.arange(1, n + 1)[None, :], axis=1)
    decay = 0.5 ** (1.0 / max(half_life, 1))
    tree = np.zeros((rows_n, n + 2))
    rows = np.arange(rows_n)
    pct, own = np.full((rows_n, n), np.nan), np.full(n, np.nan)
    total, scale = 0.0, 1.0                     # masses are stored divided by the running decay
    for t in range(n):
        scale /= decay
        if not valid[t]:
            continue
        if scale > 1e150:
            tree /= scale
            total /= scale
            scale = 1.0
        total += scale
        i = ranks[:, t].copy()
        while (i <= n).any():
            tree[rows, np.minimum(i, n + 1)] += scale
            i += i & -i
        i, acc = ranks[:, t].copy(), np.zeros(rows_n)
        while i.any():
            acc += np.where(i > 0, tree[rows, i], 0.0)
            i -= i & -i
        pct[:, t] = np.clip(acc / total, 0.0, 1.0)
        own[t] = scale / total
    return (pd.DataFrame(pct.T).ffill().fillna(0.5).to_numpy().T,
            pd.Series(own).ffill().fillna(0.0).to_numpy())


def _entropy_rows(X: np.ndarray, n_bins: int = 20) -> np.ndarray:
    """``shannon_entropy`` of every row of ``X`` at once, binned as ``np.histogram`` bins. No missing values."""
    rows_n, m = X.shape
    q75, q25 = np.percentile(X, [75, 25], axis=1)
    lo, hi = X.min(axis=1), X.max(axis=1)
    iqr, span = q75 - q25, hi - lo
    fd = np.full(rows_n, int(np.sqrt(m)))
    ok = (iqr > 1e-12) & (span > 1e-12)
    fd[ok] = np.ceil(span[ok] / (2.0 * iqr[ok] * m ** (-1.0 / 3.0)))
    bins = np.clip(fd, 5, n_bins)
    step = np.where(span > 0, span, 1.0) / bins
    edges = np.arange(n_bins + 1) * step[:, None] + lo[:, None]
    np.put_along_axis(edges, bins[:, None], hi[:, None], axis=1)
    i = np.minimum(((X - lo[:, None]) / np.where(span > 0, span, 1.0)[:, None] * bins[:, None]).astype(np.intp),
                   bins[:, None] - 1)
    i -= X < np.take_along_axis(edges, i, axis=1)
    i += (X >= np.take_along_axis(edges, i + 1, axis=1)) & (i != bins[:, None] - 1)
    counts = np.bincount((i + np.arange(rows_n)[:, None] * n_bins).ravel(), minlength=rows_n * n_bins)
    p = counts.reshape(rows_n, n_bins) / m
    k = (p > 0).sum(axis=1)
    h = -np.sum(np.where(p > 0, p * np.log2(np.where(p > 0, p, 1.0)), 0.0), axis=1)
    h = np.clip((h + (k - 1) / (2.0 * m * np.log(2))) / np.log2(bins), 0.0, 1.0)
    return np.where(k <= 1, 0.0, h)


def _order_before(order: np.ndarray, m: int) -> np.ndarray:
    """Each row's sort order over its first ``m`` days, taken from the order over all of them."""
    return order[order < m].reshape(len(order), m)


def _prefix_ranks(order: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Ranks of the ``keep`` days within each row, from the row's sort order. Shape (rows, keep.sum())."""
    out = np.empty(order.shape, dtype=np.float64)
    np.put_along_axis(out, order, np.cumsum(keep[order], axis=1, dtype=np.float64), axis=1)
    return out[:, keep]


def _score_random_markets_impl(df: pd.DataFrame, dependent_vars, prices: np.ndarray) -> np.ndarray:
    """The engine's Mood Score on each row of ``prices``, markets nothing predicts (see random_market.py).

    The arithmetic is ``_calculate_historical_mood_impl``'s through Layer 4, for all markets at once: running it
    once per market took a minute or more. A test holds the two together. Earnings Yield is 100/PE in a random
    market, so its layer mirrors PE's and only the tie at each day's own reading has to be added back.
    """
    n = len(df)
    nifty = df["NIFTY"].to_numpy(dtype=np.float64)
    n_markets = len(prices)
    move = prices / nifty
    PE = df["NIFTY50_PE"].to_numpy(dtype=np.float64) * move
    pe_ok = np.isfinite(PE[0])
    pe_order = np.argsort(PE, axis=1)

    names = [c for c in dependent_vars if c in df.columns and c not in NON_PREDICTOR_COLS]
    pct_hl = min(PCT_HALF_LIFE, n // 2) if n > 20 else max(n // 2, 5)
    pe_pct, own = _percentile_rows(PE, pct_hl)
    pe_base = 1.0 - 2.0 * pe_pct
    ey_base = pe_base + 2.0 * own

    # A predictor is one series for every market, or one per market where price is in it.
    values, pct, order = {}, {}, {}
    for v in names:
        x = df[v].to_numpy(dtype=np.float64)
        if v in random_market.PRICE_POWER:
            x = x * move ** random_market.PRICE_POWER[v]
            pct[v] = _percentile_rows(x, pct_hl)[0]
            order[v] = np.argsort(x, axis=1)
        else:
            pct[v] = adaptive_percentile(x, half_life=pct_hl)
        values[v] = x

    changes = {v: np.diff(x, axis=-1) for v, x in values.items()}
    checkpoints = _checkpoints(n)[1]
    adj = np.zeros((n_markets, n))
    scored = np.ones((n_markets, n), dtype=bool)
    weights = corrs = None
    for k, cp in enumerate(checkpoints):
        lo = checkpoints[k - 1] + 1 if k else 0
        m = lo if k else checkpoints[0] + 1
        decay_w = exponential_decay_weights(m, min(CORR_HALF_LIFE, m // 2) if m > 20 else max(m // 2, 5))
        ranked: dict[bytes, tuple] = {}
        pe_order_m = _order_before(pe_order, m)
        new_c = np.zeros((n_markets, len(names)))
        new_w = np.zeros_like(new_c)
        for j, v in enumerate(names):
            x = values[v]
            x = x[..., :m]
            keep = pe_ok[:m] & np.isfinite(x if x.ndim == 1 else x[0])
            if keep.sum() >= 3:
                key = keep.tobytes()
                if key not in ranked:
                    w = decay_w[keep] / decay_w[keep].sum()
                    a = _prefix_ranks(pe_order_m, keep)
                    a -= (a @ w)[:, None]
                    ranked[key] = (w, a * w, (a * a) @ w)
                w, aw, var_a = ranked[key]
                if x.ndim == 1:
                    b = rankdata(x[keep])
                    b = b - b @ w
                    cov, var_b = aw @ b, (b * b) @ w
                else:
                    b = _prefix_ranks(_order_before(order[v], m), keep)
                    b -= (b @ w)[:, None]
                    cov, var_b = (aw * b).sum(axis=1), (b * b) @ w
                den = np.sqrt(var_a * var_b)
                new_c[:, j] = np.where(den < 1e-12, 0.0, np.clip(cov / np.maximum(den, 1e-12), -1.0, 1.0))
            c = changes[v][..., :m - 1]
            c = c[..., np.isfinite(c if c.ndim == 1 else c[0])]
            h = (0.5 if c.shape[-1] <= 10 else
                 shannon_entropy(c) if c.ndim == 1 else _entropy_rows(c))
            new_w[:, j] = np.abs(new_c[:, j]) * np.maximum(1.0 - h, 0.1)
        new_w /= np.maximum(new_w.sum(axis=1, keepdims=True), 1e-10)
        weights = new_w if weights is None else _BLEND_ALPHA * new_w + (1.0 - _BLEND_ALPHA) * weights
        corrs = new_c if corrs is None else _BLEND_ALPHA * new_c + (1.0 - _BLEND_ALPHA) * corrs
        if names:           # no predictor has a value yet: the engine reads zero there, not the anchor
            scored[:, lo:cp + 1] = (np.abs(corrs).sum(axis=1) > 0)[:, None]
        for j, v in enumerate(names):
            signed = np.where(corrs[:, j] >= 0, weights[:, j], -weights[:, j])
            adj[:, lo:cp + 1] += signed[:, None] * (1.0 - 2.0 * pct[v][..., lo:cp + 1])

    raw = 0.5 * np.clip(0.5 * pe_base + 0.5 * adj, -1, 1) + 0.5 * np.clip(0.5 * ey_base + 0.5 * adj, -1, 1)
    raw[~scored] = 0.0
    # In slices: the OU fit holds two dozen arrays of its input's size at once.
    return np.concatenate([_ou_rescale(raw[i:i + 50])[0].astype(np.float32) for i in range(0, n_markets, 50)])


#: Markets scored together. More at once is little faster and takes more memory than a small host has.
_MARKET_CHUNK = 250


def score_random_markets(df: pd.DataFrame, dependent_vars) -> random_market.RandomMarkets:
    """1,000 markets with the active set's score on each: from ten processor-seconds for no predictors to minutes for
    thirty. No page runs this unasked; the profiles' results are shipped (chance.py)."""
    nifty = df["NIFTY"].to_numpy(dtype=np.float64)
    prices = random_market.simulate_prices(nifty)
    return random_market.RandomMarkets(
        nifty=prices.astype(np.float32),
        pe=(df["NIFTY50_PE"].to_numpy(dtype=np.float64) * (prices / nifty)).astype(np.float32),
        mood=np.concatenate([_score_random_markets_impl(df, dependent_vars, prices[i:i + _MARKET_CHUNK])
                             for i in range(0, len(prices), _MARKET_CHUNK)]))


# ══════════════════════════════════════════════════════════════════════════════
# WAVETREND OSCILLATOR  (Adapted to Mood Score instead of HLC3)
# ══════════════════════════════════════════════════════════════════════════════
# WRCI v3.5.0 core PineScript:
#   ap  = hlc3
#   esa = ema(ap, n1)                            n1 = 10
#   d   = ema(abs(ap - esa), n1)
#   ci  = (ap - esa) / math.max(0.015 * d, 1e-6) ← denom floored at 1e-6
#   tci = ema(ci, n2)                            n2 = 21
#   wt1 = tci
#   wt2 = f_smooth(wt1, wt2_len, wt2_type)       ← default ALMA, len 20
#
# Arthagati adaptation: ``ap = Mood_Score`` — the OU-normalized score, before
# the Kalman filter, already lives in the same [-100, +100] range
# that WaveTrend expects, so the oscillator levels carry their original
# interpretation. EMA is computed via pandas' ewm(span=N) which matches
# TradingView's ema() exactly, and ALMA via the ``alma()`` helper which
# matches ta.alma(src, len, offset, sigma) exactly.

def _calculate_wavetrend_impl(
    df,
    source_col: str = 'Mood_Score',
    n1: int = WT_CHANNEL_LEN,
    n2: int = WT_AVERAGE_LEN,
    signal_len: int = WT_SIGNAL_LEN,
):
    """Compute the WRCI v3.5.0 WaveTrend core on the given source column.
    Returns a DataFrame with columns ``DATE`` (passthrough), ``wt1`` (the
    Composite Index wave) and ``wt2`` (the ALMA signal line).

    Engineering notes vs. the v3.5.0 PineScript:
      • The divisor ``0.015 * d`` (d = EMA of |ap − esa|) under-flows on
        flat / warm-up segments. v3.5.0 floors it at 1e-6 — matching the
        WRCI run_full_analysis reference — rather than the legacy d.clip(0.5).
      • The WT2 signal line is ALMA(wt1, ``signal_len``, 0.85, 6) — the
        f_smooth default in v3.5.0 — replacing the legacy SMA(wt1, 4).
      • The first ``n1 + n2`` rows are masked (NaN) — Plotly skips them
        in the chart automatically, and a properly warmed-up EMA/ALMA
        emerges cleanly afterwards (ALMA's own ``signal_len``-bar warm-up
        is fully covered since signal_len ≤ n1 + n2).
    """
    if source_col not in df.columns or len(df) == 0:
        return pd.DataFrame(columns=['DATE', 'wt1', 'wt2'])

    ap  = pd.Series(df[source_col].values, dtype=np.float64)
    esa = ap.ewm(span=n1, adjust=False).mean()
    d   = (ap - esa).abs().ewm(span=n1, adjust=False).mean()
    # v3.5.0: floor the denominator (0.015 * d) at 1e-6, not d itself at 0.5.
    denom = (0.015 * d).clip(lower=1e-6)
    ci  = (ap - esa) / denom
    tci = ci.ewm(span=n2, adjust=False).mean()

    wt1 = tci
    # v3.5.0: WT2 = ALMA signal line (f_smooth default), replacing SMA(4).
    wt2 = alma(wt1, signal_len, WT_ALMA_OFFSET, WT_ALMA_SIGMA)

    # Mask warmup period — the EMAs need at least n1+n2 bars before the
    # oscillator stabilises. NaN values are skipped by Plotly.
    warmup = n1 + n2
    if len(wt1) > warmup:
        wt1.iloc[:warmup] = np.nan
        wt2.iloc[:warmup] = np.nan

    out = pd.DataFrame({
        'DATE': df['DATE'].values,
        'wt1':  wt1.values,
        'wt2':  wt2.values,
    })
    return out


def wavetrend_bands(wt1: np.ndarray) -> tuple[float, float]:
    """Overbought/oversold levels for the WaveTrend pane, from the data.

    LazyBear's +/-80 and +/-60 assume ``ci`` built from hlc3. Driven by
    Mood_Score the oscillator has a different scale: measured over synthetic
    and production-shaped data, |wt1| peaks near 70 and never reaches 80, so
    the primary band was unreachable and roughly 40% of the pane was
    permanently empty.

    The levels are quantiles of |wt1| over the FULL history — not the visible
    window — so they stay put as the user switches timeframes, and they move
    only slowly as new data arrives. Falls back to the config constants when
    there is too little history to estimate them.
    """
    finite = wt1[np.isfinite(wt1)]
    if len(finite) < 100:
        return float(WT_OB_LEVEL_1), float(WT_OB_LEVEL_2)
    mag = np.abs(finite)
    primary = float(np.quantile(mag, WT_OB_QUANTILE_1))
    secondary = float(np.quantile(mag, WT_OB_QUANTILE_2))
    # Round to a readable gridline and keep the bands apart.
    primary = max(round(primary / 5.0) * 5.0, 10.0)
    secondary = max(round(secondary / 5.0) * 5.0, 5.0)
    if secondary >= primary:
        secondary = max(primary - 5.0, 5.0)
    return primary, secondary


@st.cache_data(max_entries=5, show_spinner=False)
def calculate_wavetrend(df, source_col: str = 'Mood_Score'):
    """Cached public entry — delegates to ``_calculate_wavetrend_impl``
    with module-level constants for channel/average/signal lengths."""
    return _calculate_wavetrend_impl(
        df, source_col,
        n1=WT_CHANNEL_LEN, n2=WT_AVERAGE_LEN, signal_len=WT_SIGNAL_LEN,
    )


# ══════════════════════════════════════════════════════════════════════════════
# ANUMAAN  (anumaan.pine v2.8 on the Mood Score)
# ══════════════════════════════════════════════════════════════════════════════
# The engine and what its adaptation changes are in core/anumaan.py. Its
# series join the mood frame under an ``AN_`` prefix, as WT1/WT2 do, so the
# chart's window slices them with everything else.

@st.cache_data(max_entries=5, show_spinner=False)
def calculate_anumaan(df, source_col: str = 'Mood_Score') -> pd.DataFrame:
    """Cached public entry — anumaan.pine's engine on the given column."""
    if source_col not in df.columns or len(df) == 0:
        return pd.DataFrame()
    return anumaan_engine.run(
        df[source_col].to_numpy(dtype=np.float64),
        H=ANUMAAN_H, cover=ANUMAAN_COVER, touch=ANUMAAN_TOUCH, eta=ANUMAAN_ETA,
    )


# ══════════════════════════════════════════════════════════════════════════════
# APPLICATION ENTRYPOINT
# ══════════════════════════════════════════════════════════════════════════════

def resolve_profile(key: str, available: list[str]) -> tuple[list[str], list[str]]:
    """Return (predictors present in this sheet, names that were missing).

    A profile names columns; a sheet may not carry all of them. Missing names
    are reported rather than silently dropped, so a preset that only half
    applies is visible as such.
    """
    spec = PREDICTOR_PROFILES.get(key, {}).get("predictors")
    if spec is None:                       # "broad" — everything eligible
        return list(available), []         # an empty list is the PE profile: no predictors, none missing
    present = [p for p in spec if p in available]
    missing = [p for p in spec if p not in available]
    return present, missing


def profile_applies(key: str, present) -> bool:
    """Whether a preset can run on this sheet. No columns is a failure to resolve, except for the PE profile."""
    return bool(present) or PREDICTOR_PROFILES.get(key, {}).get("predictors") == []


def first_model(profile: str | None, available: list[str]) -> tuple[str, tuple]:
    """The profile and columns a session opens on: the ones this browser kept, if this sheet can run them."""
    if profile == "custom":
        kept = kept_columns("arthagati_columns", available)
        if kept:
            return profile, tuple(kept)
    elif profile in PREDICTOR_PROFILES:
        present, _ = resolve_profile(profile, available)
        if profile_applies(profile, present):
            return profile, tuple(present)
    return DEFAULT_PROFILE, default_predictors(available)


def eligible_predictors(df: pd.DataFrame) -> list[str]:
    """The sheet's columns that may feed the engine.

    Columns derived from NIFTY are withheld: using one makes the valuation score partly a function of the price it is
    then evaluated against, and any measured edge would be partly price predicting itself.
    """
    return [
        col for col in df.columns
        if col not in NON_PREDICTOR_COLS
        and col not in CIRCULAR_COLUMNS
        and col not in DUPLICATE_COLUMNS
        and pd.api.types.is_numeric_dtype(df[col])
        and float((df[col].notna() & (df[col] != 0)).mean() * 100) >= PREDICTOR_MIN_COVERAGE
        and df[col].nunique() >= PREDICTOR_MIN_UNIQUE
    ]


def default_predictors(available: list[str]) -> tuple:
    """The columns a first run starts on: the default profile's, or every eligible one if the sheet has none of them."""
    present, _ = resolve_profile(DEFAULT_PROFILE, available)
    return tuple(present) if profile_applies(DEFAULT_PROFILE, present) else tuple(available)


def detect_profile(active: tuple, available: list[str]) -> str:
    """Name the preset matching the active set exactly, else 'custom'.

    A profile only matches when it resolved COMPLETELY against this sheet.
    A partially-resolved preset — say two of the five Valuation columns
    present — would otherwise match a two-column active set and display the
    five-column measurement beside it, advertising evidence for a set the
    user is not running.
    """
    cur = set(active)
    for key in PREDICTOR_PROFILES:
        present, missing = resolve_profile(key, available)
        if missing:
            continue
        if profile_applies(key, present) and set(present) == cur:
            return key
    return "custom"


def shown_profile(active: tuple, available: list[str]) -> str:
    """The profile the two selectors (rail and Configuration) show.

    Custom is a choice before it is a column set: picking it changes nothing
    until a hand-picked set is applied, so the active set alone cannot say it
    was picked, and a selector that read only the active set fell straight
    back to the preset still running. The choice is kept in
    ``predictor_profile``. A preset choice shows while its columns are the
    active set; otherwise the set is matched as ``detect_profile`` does.
    """
    choice = st.session_state.get("predictor_profile")
    if choice == "custom":
        return "custom"
    if choice in PREDICTOR_PROFILES:
        present, _ = resolve_profile(choice, available)
        if profile_applies(choice, present) and set(present) == set(active):
            return choice
    return detect_profile(active, available)


def _dataset_fingerprint(raw_df: pd.DataFrame, predictors) -> tuple:
    """Key for the session engine cache: every value the engine reads.

    Row count and end dates alone missed a revision of today's row, so the tape
    showed the new close while the score still described the old one.
    """
    inputs = ["DATE", "NIFTY", "NIFTY50_PE", "NIFTY50_EY", "AD_RATIO", *sorted(predictors)]
    cols = [c for c in dict.fromkeys(inputs) if c in raw_df.columns]
    digest = int(pd.util.hash_pandas_object(raw_df[cols], index=False)
                 .to_numpy().astype(np.uint64).dot(np.arange(1, len(raw_df) + 1, dtype=np.uint64)))
    return (len(raw_df), digest, tuple(sorted(predictors)))


def _compute_engine_output(
    raw_df: pd.DataFrame,
    selected_preds,
    prog_slot,
    on_failure,
) -> pd.DataFrame:
    """Return the engine-output frame, session-cached by input fingerprint.

    The hyperparameters are config.py's, always. The cache lives in
    ``st.session_state`` so switching page or window does not re-run the engine.
    """
    fp = _dataset_fingerprint(raw_df, selected_preds)
    total_phases = int(st.session_state.get("_phase_total", 3))
    cached_fp = st.session_state.get("_engine_fp")
    if cached_fp == fp:
        cached_mood = st.session_state.get("_engine_mood_df")
        if cached_mood is not None:
            # A replay of output this session already holds: its trace was printed when it
            # was computed, so this rerun stays quiet.
            console.drop()
            _progress_bar(
                prog_slot, 90,
                "Engine Output Cached",
                "Re-using the engine frame from this session",
            )
            return cached_mood

    # ── Compute mood ────────────────────────────────────────────────────
    console.release()          # real work: print the held header and phases, then go live
    console.start_phase("Sentiment Engine", num=2, total=total_phases)
    console.step(2, "Walk-forward correlations · OU normalisation · Kalman smoothing")
    console.item("Active predictors", str(len(selected_preds)))
    _progress_bar(
        prog_slot, 50,
        "Running Sentiment Engine",
        "Walk-forward correlations · OU normalisation · Kalman smoothing",
    )
    mood_df = calculate_historical_mood(raw_df, dependent_vars=selected_preds)
    if mood_df.empty:
        prog_slot.empty()
        console.error("calculate_historical_mood returned empty DataFrame")
        usage.event("run", "failed", predictors=len(selected_preds), why="no mood scores from these predictors")
        console.end_phase("Sentiment Engine")
        on_failure()
        _hidden_pages(lambda: render_empty_state(
            "The sentiment engine returned nothing",
            "The engine produced no mood scores from these predictors, so there is nothing to show.",
            eyebrow="Engine failed",
            action_label="Press Refresh data in the rail, or choose another predictor profile",
        ), failed="the engine returned nothing")
        st.stop()
    latest_mood = float(mood_df["Mood_Score"].iloc[-1])
    console.success(f"Mood score computed: {latest_mood:+.2f}")
    console.checkpoint("Mood frame integrity", "OK")
    console.end_phase("Sentiment Engine")

    # ── Studies on the score: WaveTrend and Anumaan ─────────────────────
    console.start_phase("WaveTrend & Anumaan", num=3, total=total_phases)
    console.step(3, "WaveTrend on the Mood Score · Anumaan learned cone")
    # ── Compute WaveTrend (LazyBear · Mood-driven) ──────────────────────
    _progress_bar(
        prog_slot, 80,
        "Computing WaveTrend",
        f"LazyBear · Mood-driven · n1={WT_CHANNEL_LEN}, n2={WT_AVERAGE_LEN}",
    )
    wt_df = calculate_wavetrend(mood_df)
    mood_df["WT1"] = wt_df["wt1"].values if not wt_df.empty else 0.0
    mood_df["WT2"] = wt_df["wt2"].values if not wt_df.empty else 0.0
    _b1, _b2 = st.session_state["_wt_bands"] = wavetrend_bands(mood_df["WT1"].to_numpy(dtype=float))
    if not wt_df.empty:
        latest_wt1 = float(mood_df["WT1"].iloc[-1])
        latest_wt2 = float(mood_df["WT2"].iloc[-1])
        console.detail(
            f"WaveTrend: WT1={latest_wt1:+.2f} · WT2={latest_wt2:+.2f}  ·  "
            f"levels ±{_b1:.0f}/{_b2:.0f}"
        )

    # ── Compute Anumaan (anumaan.pine · Mood-driven) ────────────────────
    _progress_bar(
        prog_slot, 89,
        "Computing Anumaan",
        f"Learned {ANUMAAN_COVER:.0f}% cone · {ANUMAAN_H}-session horizon · trend and risk tapes",
    )
    an_df = calculate_anumaan(mood_df)
    for col in an_df.columns:
        mood_df[f"AN_{col}"] = an_df[col].to_numpy()
    if not an_df.empty:
        rec = an_df.attrs.get("record", {})
        console.detail(
            f"Anumaan: surprise {float(an_df['u'].iloc[-1]):+.2f}σ  ·  "
            f"cone {ANUMAAN_COVER:.0f}% held {rec.get('cover', float('nan')):.1%} over "
            f"{rec.get('n', 0):,} settled forecasts  ·  touches "
            f"{rec.get('touch_lo', float('nan')):.1%} / {rec.get('touch_hi', float('nan')):.1%} "
            f"(target {ANUMAAN_TOUCH:.0f}%)"
        )
    console.end_phase("WaveTrend & Anumaan")
    console.detail("Engine output cached for session — subsequent UI interactions are instant")

    # ── Persist into session cache ──────────────────────────────────────
    st.session_state["_engine_fp"]      = fp
    st.session_state["_engine_mood_df"] = mood_df

    return mood_df


def _invalidate_engine_cache() -> None:
    """Drop session-cached engine frames. Call when inputs change
    (data refreshed, predictor set changed)."""
    for k in ("_engine_fp", "_engine_mood_df", "_validation", "_wt_bands"):
        st.session_state.pop(k, None)


def _clear_engine_caches() -> None:
    """Clear this app's @st.cache_data entries — and only this app's.

    ``st.cache_data.clear()`` is process-global. On a shared deployment one
    user pressing Refresh Data used to flush every other user's cached
    frames, forcing a full recompute in sessions that had changed nothing.
    Clearing the specific wrapped functions keeps the blast radius local to
    the data this app owns.
    """
    for fn in (load_data, calculate_anchor_correlations, calculate_historical_mood,
               calculate_wavetrend, calculate_anumaan):
        try:
            fn.clear()
        except Exception:  # pragma: no cover — older Streamlit without .clear()
            st.cache_data.clear()
            break
    _invalidate_engine_cache()


# ══════════════════════════════════════════════════════════════════════════════
# APPLICATION SHELL
# ══════════════════════════════════════════════════════════════════════════════

#: The two appearances, in order. PAPER LEADS, and the order IS the default:
#: `theme_choice()` falls back to APPEARANCES[0] for any unset or unrecognised
#: value, so first-in-tuple is first-run. Kept as one fact rather than a
#: separate DEFAULT_ constant, so the toggle's left-to-right order and the
#: default can never disagree.
APPEARANCES = ("Paper", "Slate")

#: The appearance is stored under a DURABLE key rather than read back off the
#: widget. Streamlit discards a widget's state on any run that does not reach
#: it — and the rail is not reached on the cold-start branch — so reading the
#: widget key directly loses the choice the first time a run short-circuits.
_THEME_CHOICE = "appearance_choice"

def theme_choice() -> str:
    """The appearance the user last chose, always one of ``APPEARANCES``.

    A value not in the list is treated as unset. That matters across a rename:
    a session opened before this list changed still holds the old string, and
    handing an unknown option to the segmented control as its default is an
    error rather than a fallback.
    """
    choice = st.session_state.get(_THEME_CHOICE)
    return choice if choice in APPEARANCES else kept_appearance(APPEARANCES)


def _render_appearance_control() -> None:
    """The theme switch — LAST control in the rail, deliberately.

    It is the least consequential switch in the application, so it does not
    get the most valuable position in the rail. Slate is the working theme;
    Paper is for reading a result and for print.
    """
    with st.container(key="appearance"):
        st.markdown('<div class="sidebar-title">Appearance</div>', unsafe_allow_html=True)
        mode = st.segmented_control(
            "Appearance", list(APPEARANCES), key="theme_mode",
            on_change=one_stays("theme_mode", theme_choice()), label_visibility="collapsed",
            help="Slate — dark, for working. Paper — light, for reading and print.",
        )
        # Mirror into the DURABLE key and rerun, so the stylesheet at the top
        # of main() is re-injected with the new value. Without the rerun the
        # change lands half-way down the page and the run renders as a mix of
        # both themes.
        if mode is not None and mode != theme_choice():
            st.session_state[_THEME_CHOICE] = mode
            st.rerun()


def _render_footer() -> None:
    ist_now = datetime.now(pytz.UTC).astimezone(pytz.timezone("Asia/Kolkata"))
    st.markdown(
        f'<div class="app-footer"><div class="content">'
        f'\u00a9 {ist_now.year} <strong>{PRODUCT_NAME}</strong>&nbsp;&nbsp;\u00b7&nbsp; {COMPANY}'
        f'&nbsp;&nbsp;\u00b7&nbsp; {VERSION}&nbsp;&nbsp;\u00b7&nbsp; '
        f'{ist_now.strftime("%Y-%m-%d %H:%M:%S IST")}'
        f'</div></div>',
        unsafe_allow_html=True,
    )


def _apply_profile(key: str, preds: tuple) -> None:
    """Commit a preset. Predictor set changed ⇒ engine output no longer applies."""
    if set(preds) != set(st.session_state.get("active_predictors") or ()):
        _clear_engine_caches()
    st.session_state["active_predictors"] = preds
    st.session_state["predictor_profile"] = key
    st.rerun()


def _apply_predictors(preds: tuple) -> None:
    st.session_state["active_predictors"] = preds
    st.session_state["predictor_profile"] = "custom"
    _clear_engine_caches()
    st.rerun()


#: Every page: (group, title, icon, url path). One table for both navigations: the app
#: registers its pages on every run, hidden before a run, so the same addresses always resolve.
PAGES = (
    ("Engine", "Mood Engine", ":material/monitoring:", "_page_mood"),
    ("Engine", "Analogs", ":material/history:", "_page_analogs"),
    ("Engine", "Drivers", ":material/hub:", "_page_drivers"),
    ("System", "Validation", ":material/verified:", "_page_validation"),
    ("System", "Configuration", ":material/tune:", "_page_config"),
)


def _hidden_pages(render, failed: str = "") -> None:
    """Register every page, hidden, each drawing ``render`` (the landing page, or a failure).

    Before a run there is nothing for the pages to show, and the app used to return before
    registering them at all. A session that starts on a page's address, or restarts under an
    open one (Streamlit Cloud reboots the app on every push to main, and wakes a sleeping one
    the same way), then held links to pages it had never registered: the landing page showed,
    and every link in the rail did nothing until the next run. Registered and hidden, every
    address resolves, the stale links go, and the page the reader was on comes back after Run.
    """
    def page() -> None:
        with usage.drawing("Start", failed=failed):
            render()
            _render_footer()

    st.navigation([st.Page(page, title=title, icon=icon, url_path=path, default=(i == 0))
                   for i, (_, title, icon, path) in enumerate(PAGES)], position="hidden").run()


def _render_rail(available_predictors: list[str] | None) -> None:
    """The control rail. ``None`` when there is no sheet to choose a model against.

    Everything GLOBAL lives here — which model, what to do with the session,
    how the app looks. Everything LOCAL to a page (the chart window) lives on
    that page, in the panel header of the chart it reframes. A control's
    position is the only reliable statement of its scope, so the two are
    never mixed.

    Rail order is by frequency of use: Model (every few visits) → Session
    (occasionally) → Readout (read-only) → Appearance (almost never).

    st.navigation pins its page-nav to the TOP of the sidebar by design, so
    this content renders below it and `.nav-brand` is lifted above the nav
    by CSS.
    """
    with st.sidebar:
        render_nav_brand()

        if available_predictors is not None:
            st.markdown('<div class="sidebar-title">Model</div>', unsafe_allow_html=True)
            _active = tuple(st.session_state["active_predictors"])
            _shown = shown_profile(_active, available_predictors)
            _keys = list(PREDICTOR_PROFILES) + ["custom"]
            _labels = {k: PREDICTOR_PROFILES[k]["label"] for k in PREDICTOR_PROFILES}
            _labels["custom"] = "Custom"
            _chosen = st.selectbox(
                "Predictor profile", options=_keys,
                index=_keys.index(_shown) if _shown in _keys else len(_keys) - 1,
                format_func=lambda k: (
                    _labels[k] if k == "custom"
                    else " · ".join(filter(None, (_labels[k], str(
                        len(resolve_profile(k, available_predictors)[0]) or ""))))
                ),
                label_visibility="collapsed",
                help="Preset predictor mixes. Custom opens the column picker on "
                     "Configuration, which also carries each preset's recorded "
                     "measurement.",
            )
            # Act only on a change the user made, i.e. a value other than the one
            # the selector was opened at.
            if _chosen != _shown:
                if _chosen == "custom":
                    # The picker needs more width than the rail has, so it lives
                    # on Configuration: open it there (see the navigation below).
                    # Rerun at once, even when already there: the rail must
                    # re-render opened at Custom, or its next pick is lost.
                    st.session_state["predictor_profile"] = "custom"
                    st.session_state["_open_custom_picker"] = True
                    st.rerun()
                else:
                    _preds, _ = resolve_profile(_chosen, available_predictors)
                    if profile_applies(_chosen, _preds):
                        _apply_profile(_chosen, tuple(_preds))

        st.markdown('<div class="sidebar-title">Session</div>', unsafe_allow_html=True)
        if st.button("Refresh data", width="stretch"):
            usage.event("session", "reset", by="Refresh data")
            _clear_engine_caches()
            st.rerun()

        _render_appearance_control()


def main():
    # ─── Resolve the appearance BEFORE anything is styled ──────────────────
    # This must run first. `theme` is written by the appearance control, which
    # renders deep in the rail — i.e. AFTER this line. On the rerun following a
    # click, inject_css() would otherwise still see the PREVIOUS appearance
    # while every chart, which resolves its palette at render time further down
    # the script, already saw the new one: a page whose chrome and whose plots
    # disagree about which theme is active. Deriving it here, from the durable
    # choice, makes the whole run agree on one value.
    st.session_state["theme"] = "light" if theme_choice() == "Paper" else "dark"
    inject_css(theme=st.session_state["theme"])
    keep_view("arthagati_window", "tf_selected", [t for t in TIMEFRAMES if t != "1W"], "1Y")
    keep_view("arthagati_profile", "predictor_profile", [*PREDICTOR_PROFILES, "custom"], DEFAULT_PROFILE)
    keep_columns("arthagati_columns", st.session_state.get("active_predictors"))

    usage.begin()
    usage.view(window=st.session_state.get("tf_selected"), profile=st.session_state.get("predictor_profile"),
               theme=theme_choice())
    st.session_state.setdefault("tf_selected", "1Y")      # the first panel drawn names its window too
    st.session_state.setdefault("analysis_started", False)
    st.session_state.setdefault("active_predictors", None)
    st.session_state.setdefault("active_instrument", "NIFTY 50")

    # One main-area progress slot, created up front so the same themed bar
    # drives the fetch, the correlations, the engine and the oscillators
    # rather than a spinner handing off to a bar with a gap between them.
    progress_slot = st.empty()

    # ─── Cold start ────────────────────────────────────────────────────────
    if not st.session_state["analysis_started"]:
        with st.sidebar:
            render_nav_brand()
            st.markdown('<div class="sidebar-title">Session</div>', unsafe_allow_html=True)
            if st.button("Run analysis", width="stretch", type="primary"):
                st.session_state["analysis_started"] = True
                st.rerun()
            _render_appearance_control()
        _hidden_pages(lambda: render_landing_page(
            version=VERSION,
            sheet_configured=bool(SHEET_ID and SHEET_GID),
        ))
        return

    # ─── Ingestion ─────────────────────────────────────────────────────────
    run_id = generate_run_id()
    # A rerun whose engine output is already in this session is a replay, not a run: hold
    # the trace until the engine says which (see _compute_engine_output).
    if st.session_state.get("_engine_fp"):
        console.hold()
    console.header(f"{PRODUCT_NAME} · Analysis", VERSION, run_id=run_id)
    console.main_header("Inputs", {
        "Mode":  "Streamlit interactive",
        "Sheet": "configured" if SHEET_ID else "(env not set)",
    })
    _total = 3
    st.session_state["_phase_total"] = _total
    console.start_phase("Data Ingestion", num=1, total=_total)
    console.step(1, "Fetching market data from Google Sheets (GViz API)")
    _progress_bar(progress_slot, 5, "Fetching market data", "Google Sheets · gviz API · CSV decode")
    run_t0 = time.perf_counter()
    try:
        raw_df = load_data()
    except Exception as exc:                           # noqa: BLE001 — boundary
        progress_slot.empty()
        console.failure("Data load", f"{_redact(exc)} {getattr(exc, 'detail', '')}".strip())
        console.end_phase("Data Ingestion")
        _render_rail(None)
        # Only a SheetError is written for the reader: anything else can quote the URL.
        reason = (str(exc) if isinstance(exc, SheetError) else
                  "Something unexpected went wrong while reading the sheet. The detail is in the app's log.")
        usage.event("source", "failed", "sheet", since=run_t0, why=_redact(exc))
        _hidden_pages(lambda: render_empty_state(
            "The data could not be loaded", reason, eyebrow="Ingestion failed",
            action_label="Press Refresh data in the rail to try again"), failed="the sheet could not be read")
        st.stop()
    console.success(f"Loaded {len(raw_df):,} rows × {len(raw_df.columns)} columns")
    console.item("Date range", f"{raw_df['DATE'].min().date()} → {raw_df['DATE'].max().date()}")
    console.end_phase("Data Ingestion")

    available_predictors = eligible_predictors(raw_df)
    current_preds = st.session_state.get("active_predictors")
    if current_preds is None:
        st.session_state["predictor_profile"], st.session_state["active_predictors"] = first_model(
            st.session_state.get("predictor_profile"), available_predictors)
    else:
        valid = tuple(p for p in current_preds if p in available_predictors)
        # Empty on purpose under the PE profile; empty because the sheet lost the columns otherwise.
        st.session_state["active_predictors"] = valid if valid or not current_preds else tuple(available_predictors)

    selected_preds = st.session_state["active_predictors"]

    # ─── Engine ────────────────────────────────────────────────────────────
    replay = st.session_state.get("_engine_fp") == _dataset_fingerprint(raw_df, selected_preds)
    mood_df = _compute_engine_output(
        raw_df, selected_preds, progress_slot,
        # The rail is drawn in every state, so what the failure screen tells the
        # reader to press is there to be pressed.
        on_failure=lambda: _render_rail(available_predictors),
    )
    _progress_bar(progress_slot, 100, "Ready", "All stages complete")
    time.sleep(0.12)
    progress_slot.empty()

    latest = mood_df.iloc[-1]
    latest_date = raw_df["DATE"].max()
    today_ist = datetime.now(pytz.timezone("Asia/Kolkata")).date()
    data_age = (pd.Timestamp(today_ist) - latest_date).days
    selected_tf = st.session_state.get("tf_selected", "1Y")

    console.summary("Pipeline summary", {
        "Predictors":     f"{len(selected_preds)} active",
        "Rows":           f"{len(mood_df):,}",
        "Mood Score":     f"{latest['Mood_Score']:+.2f} ({latest.get('Mood', '—')})",
        "Regime":         str(latest.get("Regime", "Unknown")),
        "OU Half-Life":   f"{latest.get('OU_Half_Life', 0):.0f} sessions",
        "Hurst":          f"{latest.get('Hurst', 0.5):.2f}",
        "Market Entropy": f"{latest.get('Market_Entropy', 0.5):.2f}",
    })
    console.end_run()
    if not replay:
        usage.event("run", "ok", since=run_t0, predictors=len(selected_preds), rows=len(raw_df),
                    to=fmt.when(latest_date, "%d %b %Y"))

    _render_rail(available_predictors)
    # Freshness and the as-of date are the command bar's chip; the rail holds controls only.
    _status_label, _status_tone = fmt.age_label(sessions_between(latest_date, last_closed_day()))

    # ─── Notices: computed once, rendered under the command bar ────────────
    # These used to render as full-width boxes at the very top of the page,
    # which put the reading itself below the fold on exactly the days the data
    # most needed scrutiny. One row each, severity on the left rule, and now
    # BELOW the thing they qualify rather than above it.
    notices: list[dict] = []
    if data_age > STALE_DATA_DAYS:
        console.warning(f"Stale data — last point is {latest_date.date()} ({data_age}d old)")
        notices.append({
            "kind": "warning", "title": "Stale data",
            "body": f"The last observation is {fmt.when(latest_date)} — {data_age} days old. "
                    "Every reading on this screen describes that date, not the current "
                    "market. Update the source sheet, then press Refresh data.",
        })
    _warm = warmup_note(mood_df)
    if _warm:
        notices.append({"kind": "info", "title": "Warm-up rows present", "body": _warm})

    # ─── Page shell ────────────────────────────────────────────────────────
    def _shell() -> None:
        """The page chrome, identical on every page.

        Order is fixed and means something: the TAPE (the world) sits above the
        COMMAND BAR (this reading), which sits above the NOTICE RAIL (the
        caveats on it). Page content follows.
        """
        render_ticker(raw_df)
        _mood = float(latest["Mood_Score"])
        _band, _ = sig.mood_state(_mood)
        render_top_bar(
            target=f"NIFTY 50 · {_band}",
            price=float(latest["NIFTY"]),
            change_pct=_nifty_change(mood_df),
            status_label=_status_label,
            status_tone={"pos": "success", "warn": "warning",
                         "neg": "danger"}.get(_status_tone, "neutral"),
            meta_items=[
                ("Mood", f"{_mood:+.1f}"),
                ("Regime", str(latest.get("Regime", "Unknown"))),
                ("Window", selected_tf),
                ("As of", fmt.when(latest_date, "%d %b %Y")),
            ],
        )
        render_notice_rail(notices)

    def _safe(name: str, fn) -> None:
        """Render a page's content with graceful error handling.

        A page that raises must not take the shell with it — the command bar
        and the tape carry state the reader needs in order to understand that
        something failed at all.
        """
        try:
            fn()
        except Exception as exc:                       # noqa: BLE001 — boundary
            usage.broken(name, exc)
            render_empty_state(
                f"{name} could not be rendered",
                str(exc),
                eyebrow="Page error",
                action_label="Try Refresh data, or a different predictor profile",
            )

    # What Validation and Analogs test against. Shipped for the profiles. For any other set it is measured only when
    # asked, and kept for the session: it is a minute or more of a processor, and the host throttles an app for that.
    chance_key = (chance.key(selected_preds), len(mood_df))

    def _ask_for_chance() -> None:
        st.session_state["_chance_asked"] = chance_key

    def chance_result():
        """The random markets' results for the active set, or None where they are neither shipped nor asked for."""
        found = chance.shipped(mood_df, selected_preds)
        if found is not None or st.session_state.get("_chance_asked") != chance_key:
            return found
        kept_key, kept = st.session_state.get("_chance", (None, None))
        if kept_key != chance_key:
            with st.spinner("Running the engine on 1,000 markets nothing predicts. This can take several minutes…"):
                t0 = time.perf_counter()
                kept = chance.measure(mood_df, score_random_markets(raw_df, selected_preds))
                usage.event("run", "ok", "1,000 random markets", since=t0, predictors=len(selected_preds))
            st.session_state["_chance"] = (chance_key, kept)
        return kept

    # ─── Pages — thin wrappers. None recomputes the pipeline above. ────────
    def _page_mood() -> None:
        with usage.drawing("Mood Engine"):
            _shell()
            _safe("Mood Engine", lambda: render_mood(
                mood_df, timeframes=TIMEFRAMES, mood_scale=MOOD_SCALE,
                ou_proj_sessions=OU_PROJ_SESSIONS))
            _render_footer()

    def _page_analogs() -> None:
        with usage.drawing("Analogs"):
            _shell()
            _safe("Analogs", lambda: render_analogs(mood_df, chance_result(), _ask_for_chance))
            _render_footer()

    def _page_drivers() -> None:
        with usage.drawing("Drivers"):
            _shell()
            _safe("Drivers", lambda: render_drivers(
                raw_df, active_preds=selected_preds, available_predictors=available_predictors,
                calculate_anchor_correlations=calculate_anchor_correlations,
                shannon_entropy=shannon_entropy))
            _render_footer()

    def _page_validation() -> None:
        with usage.drawing("Validation"):
            _shell()
            _safe("Validation", lambda: render_validation(mood_df, raw_df, chance_result(), _ask_for_chance))
            _render_footer()

    def _page_config() -> None:
        with usage.drawing("Configuration"):
            _shell()
            _safe("Configuration", lambda: render_config(
                available_predictors=available_predictors,
                resolve_profile=resolve_profile, detect_profile=detect_profile, profile_applies=profile_applies,
                shown_profile=shown_profile, on_profile_change=_apply_profile, on_predictors_change=_apply_predictors))
            _render_footer()

    # Mood Engine leads: it is the instrument, and every reading in the app is
    # taken off it. There was an Overview in front of it that restated the same
    # numbers out of the same frames, which only gave the two surfaces a way to
    # disagree about which window they were showing. The other engine surfaces
    # follow, Validation as the independent check on all of them.
    render_page = {"Mood Engine": _page_mood, "Analogs": _page_analogs, "Drivers": _page_drivers,
                   "Validation": _page_validation, "Configuration": _page_config}
    pages: dict = {}
    by_title: dict = {}
    for i, (group, title, icon, path) in enumerate(PAGES):
        page = st.Page(render_page[title], title=title, icon=icon, url_path=path, default=(i == 0))
        pages.setdefault(group, []).append(page)
        by_title[title] = page
    current = st.navigation(pages, position="sidebar")
    # Custom picked in the rail: its column picker is on Configuration, which
    # opens with the picker scrolled into view.
    if st.session_state.pop("_open_custom_picker", False):
        st.session_state["_scroll_to_picker"] = True
        if current.title != "Configuration":
            st.switch_page(by_title["Configuration"])
    current.run()


def _nifty_change(mood_df) -> float | None:
    """Session change in the index, in PERCENT POINTS.

    Percent points, not a fraction: the command bar prints it with "%.2f%%",
    and handing it a fraction is how a sub-1% session — i.e. most of them —
    ends up printing as "0.00%".
    """
    if mood_df is None or len(mood_df) < 2 or "NIFTY" not in mood_df.columns:
        return None
    tail = mood_df["NIFTY"].to_numpy(dtype=float)[-2:]
    if not np.isfinite(tail).all() or tail[0] == 0:
        return None
    return float((tail[1] / tail[0] - 1.0) * 100.0)


if __name__ == "__main__":
    console.resume()            # each rerun starts with nothing held and nothing quiet
    try:
        main()
    finally:
        console.release()       # a run that stopped early still prints what it held
