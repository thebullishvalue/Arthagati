# -*- coding: utf-8 -*-
"""
ARTHAGATI — Shared configuration.

Single source of truth for column schemas, model hyperparameters, and
display constants. Both ``arthagati.py`` (the Streamlit entrypoint) and
the ``ui/`` view modules import from here.

Why this module exists
----------------------
``ui/tabs/*.py`` used to import its constants ``from arthagati``.
Streamlit executes the entrypoint under the module name ``__main__``, so
that import does not hit ``sys.modules`` — it re-executes the entire
entrypoint as a *second* module object, duplicating every module-level
side effect (page config, CSS injection) and creating a divergent copy of
the engine's globals. Constants live here so no module ever has to import
the running script.
"""

from __future__ import annotations

# ══════════════════════════════════════════════════════════════════════════════
# IDENTITY — single source of truth for every version string in the repo
# ══════════════════════════════════════════════════════════════════════════════

VERSION      = "v2.14.0"
PRODUCT_NAME = "Arthagati"
COMPANY      = "@thebullishvalue"

# ══════════════════════════════════════════════════════════════════════════════
# DATA SCHEMA
# ══════════════════════════════════════════════════════════════════════════════

EXPECTED_COLUMNS: list[str] = [
    'DATE', 'NIFTY',
    'AD_RATIO', 'REL_AD_RATIO', 'REL_BREADTH', 'BREADTH', 'COUNT',
    'NIFTY50_PE', 'NIFTY50_EY', 'NIFTY50_DY', 'NIFTY50_PB',
    'IN10Y', 'IN02Y', 'IN30Y', 'INIRYY',
    'REPO', 'CRR',
    'US02Y', 'US10Y', 'US30Y', 'US_FED',
    'PE_DEV', 'EY_DEV',
]

# Default predictor set — chosen by measurement, not by argument.
#
# Selection protocol (research/): 65 sheet columns -> 37 eligible after
# removing NIFTY-derived columns (a valuation score must not be a function of
# price when it is then scored against price returns) and duplicates of
# columns the app derives itself. Redundant predictors were collapsed by
# correlation cluster (|rho| >= 0.90) to 24 representatives, then greedy
# forward selection maximised out-of-sample Spearman rho against forward
# NIFTY returns on the DEVELOPMENT window only (2006-2021). The holdout
# (2021-2026) was scored once, at the end.
#
#   development rho:  current 12 +0.189  ->  selected 4 +0.334
#   holdout rho:      current 12 +0.526  ->  selected 4 +0.544  (p = 0.005)
#
# All four are rate and liquidity variables. The breadth family — AD_RATIO,
# REL_AD_RATIO, REL_BREADTH, BREADTH, COUNT — ranked at the bottom of the
# univariate screen (rho +0.10 to +0.14 against +0.29 for SPREAD_02Y) and a
# breadth-only engine scores +0.434 on the holdout against +0.544 here.
#
# Honest caveat: the holdout gap between predictor sets is small (+0.53 to
# +0.55 across every set tested, breadth-only excepted). Most of the dev-set
# improvement did not transfer. See the ablation note in README — the edge
# belongs mainly to the PE anchor, not to the predictor mix.
#
# Audit, 2026-12-03 (the figures above are from 2026-08-18 and the v2.13
# engine): re-run walk-forward, the same greedy selection lost to the PE
# anchor alone on the next two unseen years at 5 of 7 origins, and this set
# beats the anchor in 32/32 re-cuts of the selection years but 4/21 of the
# holdout. Kept as the default pending that decision.
DEPENDENT_VARS: list[str] = [
    'SPREAD_02Y',        # India 2Y minus US 2Y — cross-market policy spread
    'US_TERM_SPREAD',    # US 10Y - 2Y, derived in load_data()
    'CRR',               # Cash reserve ratio — domestic liquidity
    'US02Y',             # US 2-year yield — global rate anchor
]

# Everything eligible, offered in the sidebar multiselect. Columns derived
# from NIFTY are deliberately absent: selecting them would make the score a
# function of the price it is meant to be evaluated against.
CIRCULAR_COLUMNS: frozenset[str] = frozenset({
    'GAIN', 'LOSS', 'AVG GAIN', 'AVG LOSS', 'RS', 'RSI',
    'NIFTY MA20', 'STD MA20', 'BOL TEST MA20', '% CHNG',
    'OSC.', 'OSC MA50', 'NIFTY MA 90', 'NIFTY MA200 (8d lag)',
    'SPREAD90', 'SPREAD200', 'RVOL_20D',
    'COR. PE', 'PE_DEV', 'COR. EY', 'EY_DEV',
    'REGIME', 'SIGNAL_STR', 'BTD', 'STT', 'SPREAD',
})

# Sheet columns that duplicate something load_data() derives itself. Offering
# both would let the same yield-curve information be counted twice.
DUPLICATE_COLUMNS: frozenset[str] = frozenset({
    'IN_YC (10-2)',   # == IN_TERM_SPREAD
    'US_YC (10-2)',   # == US_TERM_SPREAD
})

# Minimum quality for a column to be offered as a predictor at all.
PREDICTOR_MIN_COVERAGE = 60.0   # percent of rows non-null and non-zero
PREDICTOR_MIN_UNIQUE   = 10     # distinct values

# Columns that are anchors or index keys, never predictors.
NON_PREDICTOR_COLS: frozenset[str] = frozenset({'DATE', 'NIFTY', 'NIFTY50_PE', 'NIFTY50_EY'})

# Columns the engine cannot synthesise a safe fallback for. Absence is a
# hard data-quality fault, surfaced in the UI rather than papered over.
REQUIRED_COLUMNS: tuple[str, ...] = ('DATE', 'NIFTY', 'NIFTY50_PE')

# ══════════════════════════════════════════════════════════════════════════════
# TIMEFRAMES
# ══════════════════════════════════════════════════════════════════════════════
# Values are CALENDAR days and are applied as a date filter against the last
# available observation — never as a row count. Taking `.tail(365)` on a
# trading-day series yields ~510 calendar days, so every window used to be
# ~1.4x longer than its label claimed.

TIMEFRAMES: dict[str, int | None] = {
    '1W':  7,
    '1M':  30,
    '3M':  90,
    '6M':  180,
    'YTD': None,   # resolved at runtime from 1 Jan of the last data year
    '1Y':  365,
    '2Y':  730,
    '5Y':  1825,
    'MAX': None,   # all available rows
}

# ══════════════════════════════════════════════════════════════════════════════
# MOOD ENGINE
# ══════════════════════════════════════════════════════════════════════════════

CORR_HALF_LIFE   = 504    # ~2 trading years; exponential recency weight for Spearman
PCT_HALF_LIFE    = 1260   # ~5 trading years; recency weight for adaptive ECDF (see below)
MOOD_SCALE       = 30.0   # points per standard deviation: score = −MOOD_SCALE · probit(percentile)
MOOD_P_CLIP      = 0.001  # percentile clipped to [p, 1−p] before the probit, so |score| ≤ ~93

# Valuation memory. The anchor is PE's decay-weighted percentile in its own
# history. Measured on the reference sheet (2006-2026, v2.14.0 study): a
# 1-year half-life turns the score into "PE against the past year", an
# oscillator; the edge against forward NIFTY returns rises to a 4-5 year
# half-life and is flat beyond it (holdout rho 0.549 at 1y, 0.596 at 5y,
# 0.601 never forgetting). Chosen walk-forward on past data only, long memory
# won at every origin from 2010 to 2024 and beat 1y on the next two unseen
# years at 8 of 8. Five years rather than "never" so the anchor can still
# adapt if Indian valuations re-rate for good.

# PE methodology breaks: dates on which the sheet's PE changed basis rather
# than value. On 2021-03-31 NSE moved NIFTY's PE to consolidated earnings:
# implied earnings (NIFTY / PE) jump 20.5% in a day, against a largest other
# daily move of 8.5% in twenty years. The engine scales the anchor's history
# before each break by the jump the sheet itself shows that day, so the
# percentile compares like with like. Rows before a break score exactly as
# before (one constant scales their whole history); without it the post-2021
# score carried a bullish bias of about 17 points. PE shown elsewhere in the
# app stays as the sheet has it.
PE_METHOD_BREAKS: tuple[str, ...] = ("2021-03-31",)
PE_BREAK_MIN_JUMP = 0.10  # splice only if implied earnings moved > 10% that day
KALMAN_CI_Z      = 1.96   # Kalman confidence band (≈95%)
KALMAN_HALF_LIFE = 126    # Kalman fading memory half-life (trading days)

# Mood classification bands — fixed, so "Bullish" means the same thing every
# day (VISION.md §6). Since v2.14.0 the score is −30 · probit(PE percentile),
# so the bands are one and two standard deviations of PE's position in its
# own history. The distribution is lopsided because NIFTY spent long
# stretches expensive against its history: over 2006-2026, 10% Very Bearish,
# 23% Bearish, 60% Neutral, 6% Bullish, 1% Very Bullish (Measured profile
# shares differ: predictors average toward the middle). Mean forward 250-day
# NIFTY return by band on the anchor: +6 / +4 / +11 / +38 / +64%. The cheap
# side grades; the expensive side says "below average" without grading
# further, because expensive markets can stay expensive.
MOOD_BAND_INNER = 30      # Neutral <-> Bullish / Bearish        (1 σ)
MOOD_BAND_OUTER = 60      # Bullish / Bearish <-> Very Bullish / Very Bearish   (2 σ)
DATA_TTL         = 3600   # Streamlit cache TTL for the Google Sheets fetch (seconds)

# Walk-forward correlation rebalancing.
# Statistics for segment k are estimated on data through checkpoint k−1, so
# every score at or after CORR_MIN_WARMUP is strictly causal. Rows before
# CORR_MIN_WARMUP are flagged Is_Warmup and excluded from all evaluation.
CORR_MIN_WARMUP       = 252   # warm-up length; scores before this are flagged
CORR_REBALANCE_PERIOD = 63    # expanding-window rebalance interval (≈quarterly)

# Regime diagnostics. Hurst on a smoothed sentiment index sits far above the
# 0.5 random-walk boundary (empirically ~84% of observations), so a fixed
# theoretical threshold collapses the four-quadrant scheme into one label.
# Both axes are therefore split at their own EXPANDING median — causal, and
# self-calibrating to the series. Labels are relative, not absolute.
REGIME_WINDOW       = 90    # Hurst / entropy lookback (trading days)
REGIME_MIN_HISTORY  = 252   # observations before adaptive thresholds engage
REGIME_SMOOTH       = 10    # smoothing applied to both axes before classification

# ══════════════════════════════════════════════════════════════════════════════
# WAVETREND
# ══════════════════════════════════════════════════════════════════════════════

WT_CHANNEL_LEN  = 10        # Channel length (PineScript: n1)
WT_AVERAGE_LEN  = 21        # Average length (PineScript: n2)
WT_SIGNAL_LEN   = 20        # Signal-line length (PineScript: wt2_len)
WT_SIGNAL_TYPE  = "ALMA"    # Signal-line smoother (PineScript: wt2_type)
WT_ALMA_OFFSET  = 0.85      # ALMA offset (ta.alma default)
WT_ALMA_SIGMA   = 6         # ALMA sigma  (ta.alma default)

# OB/OS levels are CALIBRATED FROM THE DATA, not inherited from LazyBear.
# The original ±80 / ±60 assume `ci` built from hlc3; driven by Mood_Score
# instead, |wt1| empirically peaks around 70 and never reaches 80, leaving
# the primary band permanently unreachable. These quantiles of |wt1| over
# the full history are used instead, with the constants below as fallbacks
# for short series.
WT_OB_QUANTILE_1 = 0.95     # primary band  = this quantile of |wt1|
WT_OB_QUANTILE_2 = 0.80     # secondary band
WT_OB_LEVEL_1   = 60        # fallback overbought primary
WT_OB_LEVEL_2   = 40        # fallback overbought secondary
WT_OS_LEVEL_1   = -60       # fallback oversold primary
WT_OS_LEVEL_2   = -40       # fallback oversold secondary

# ══════════════════════════════════════════════════════════════════════════════
# ANUMAAN  (anumaan.pine v2.8, adapted to the Mood Score — see core/anumaan.py)
# ══════════════════════════════════════════════════════════════════════════════
# The script's own defaults. Its widths are LEARNED on this series, so these
# set what is asked of the cone and the touch levels, not how wide they are.

ANUMAAN_H     = 10      # horizon in sessions: the cone, the touch levels, the ladder (H/2, H, 2H, 4H)
ANUMAAN_COVER = 80.0    # cone coverage, percent
ANUMAAN_TOUCH = 20.0    # touch-level probability within the horizon, percent
ANUMAAN_ETA   = 0.02    # learning speed of the widths

# ══════════════════════════════════════════════════════════════════════════════
# SIMILAR PERIODS
# ══════════════════════════════════════════════════════════════════════════════

SIMILAR_W_MAHA  = 0.55   # Mahalanobis distance weight
SIMILAR_W_TRAJ  = 0.35   # trajectory cosine-similarity weight
SIMILAR_W_RECV  = 0.10   # recency decay weight
TRAJ_WINDOW     = 20     # trajectory comparison window (trading days)
SIMILAR_ROC_LEN = 14     # NIFTY rate-of-change period in the state vector

# Adjacent trading days are near-identical states. Without a separation
# constraint the "top 10 analogs" routinely collapse onto two or three
# episodes, and the median forward return is then quoted as if it came from
# ten independent observations.
SIMILAR_MIN_SEPARATION = 20   # trading days between accepted analogs
SIMILAR_EXCLUDE_TAIL   = 90   # trailing rows excluded (max forward horizon)

BACKTEST_HORIZON = 20    # forward-return horizon for the backtest scatter

# ══════════════════════════════════════════════════════════════════════════════
# DISPLAY
# ══════════════════════════════════════════════════════════════════════════════

OU_PROJ_DAYS    = 90     # OU mean-reversion projection horizon (calendar days)
STALE_DATA_DAYS = 4      # calendar-day age before the staleness banner fires

# ══════════════════════════════════════════════════════════════════════════════
# PREDICTOR PROFILES
# ══════════════════════════════════════════════════════════════════════════════
#
# Presets for the sidebar dropdown, each carrying the measurement that
# justifies it. The numbers below were recorded on the reference sheet
# (see PROFILE_MEASUREMENT_CONTEXT) — they are a RECORD, not a live claim.
# The Signal Validation view re-measures whatever set is actually active.
#
# Re-measured under the v2.14.0 anchor (spliced PE, 5-year memory, probit
# scale) with validation.py's own single cut of the holdout. Robustness
# note: against the PE anchor ALONE (holdout 0.611 on that cut), averaged
# over 21 re-cuts of the holdout blocks, every preset scores lower (Measured
# -0.022, Rates -0.019, Broad -0.024, Breadth -0.205) and none is better in
# most of the twenty calendar years. The single cut favours Measured and
# Rates; the re-cuts do not.
#
# `predictors = None` means "every eligible column in the loaded sheet",
# resolved at runtime. Names absent from a sheet are dropped with a note
# rather than causing an error.

PROFILE_MEASUREMENT_CONTEXT: dict = {
    "sheet":         "NIFTY · reference sheet",
    "rows":          5058,
    "span":          "2006-06-08 → 2026-12-03",
    "holdout":       "2021-10-26 onward (1264 rows)",
    "validated_on":  "+20D, +60D, +125D",
    "descriptive":   "+250D — holdout too short to validate at that length",
    "baseline_rho":  0.6238,   # -PE alone, no engine, same window
    "measured_date": "2026-12-03",
    "permutations":  200,
}

PREDICTOR_PROFILES: dict[str, dict] = {
    "measured": {
        "label":       "Measured",
        "blurb":       "Chosen by measurement: greedy forward selection on 2006–2021, holdout scored once. Rate and liquidity variables only.",
        "predictors":  [
            "SPREAD_02Y",
            "US_TERM_SPREAD",
            "CRR",
            "US02Y",
        ],
        "measured": {
            "n":            4,
            "dev_rho":      0.4736,
            "holdout_rho":  0.6402,
            "p_value":      0.005,
            "verdict":      "Edge Confirmed",
            "per_horizon":  {20: 0.497, 60: 0.754, 125: 0.67, 250: 0.609},
        },
    },
    "rates": {
        "label":       "Rates & Liquidity",
        "blurb":       "Thematic: the policy-rate and yield-curve family, including the ones selection did not keep.",
        "predictors":  [
            "SPREAD_02Y",
            "US02Y",
            "CRR",
            "RATE_SPREAD",
            "IN_REAL_Y",
            "IN10Y",
            "YIELD_SPREAD",
            "REPO",
        ],
        "measured": {
            "n":            8,
            "dev_rho":      0.389,
            "holdout_rho":  0.6464,
            "p_value":      0.005,
            "verdict":      "Edge Confirmed",
            "per_horizon":  {20: 0.501, 60: 0.742, 125: 0.697, 250: 0.643},
        },
    },
    "broad": {
        "label":       "Broad",
        "blurb":       "Every eligible column in the sheet. Maximum coverage, most dilution — the engine normalises weights, so weak predictors take weight from strong ones.",
        "predictors":  None,  # resolved at runtime: all eligible columns
        "measured": {
            "n":            37,
            "dev_rho":      0.4034,
            "holdout_rho":  0.6099,
            "p_value":      0.005,
            "verdict":      "Edge Confirmed",
            "per_horizon":  {20: 0.462, 60: 0.719, 125: 0.649, 250: 0.652},
        },
    },
    "valuation": {
        "label":       "Valuation & Volatility",
        "blurb":       "Thematic: price-to-book, dividend yield, VIX, USDINR, real yield.",
        "predictors":  [
            "NIFTY50_PB",
            "NIFTY50_DY",
            "INDIAVIX",
            "USDINR",
            "IN_REAL_Y",
        ],
        "measured": {
            "n":            5,
            "dev_rho":      0.4034,
            "holdout_rho":  0.5931,
            "p_value":      0.005,
            "verdict":      "Edge Confirmed",
            "per_horizon":  {20: 0.461, 60: 0.693, 125: 0.625, 250: 0.616},
        },
    },
    "legacy_29": {
        "label":       "Legacy · v2.9",
        "blurb":       "The v2.9.0 default. Term spreads promoted on the strength of VISION §2-I — which measurement did not support.",
        "predictors":  [
            "AD_RATIO",
            "REL_AD_RATIO",
            "REL_BREADTH",
            "COUNT",
            "IN_TERM_SPREAD",
            "US_TERM_SPREAD",
            "IN10Y",
            "US10Y",
            "INIRYY",
            "REPO",
            "NIFTY50_DY",
            "NIFTY50_PB",
        ],
        "measured": {
            "n":            12,
            "dev_rho":      0.3701,
            "holdout_rho":  0.6022,
            "p_value":      0.005,
            "verdict":      "Edge Confirmed",
            "per_horizon":  {20: 0.448, 60: 0.703, 125: 0.655, 250: 0.665},
        },
    },
    "classic_28": {
        "label":       "Classic · v2.8",
        "blurb":       "The original shipped default: breadth, the full yield ladder, and two valuation ratios.",
        "predictors":  [
            "AD_RATIO",
            "REL_AD_RATIO",
            "REL_BREADTH",
            "COUNT",
            "IN10Y",
            "IN02Y",
            "IN30Y",
            "INIRYY",
            "REPO",
            "US02Y",
            "US10Y",
            "US30Y",
            "NIFTY50_DY",
            "NIFTY50_PB",
        ],
        "measured": {
            "n":            14,
            "dev_rho":      0.3959,
            "holdout_rho":  0.5688,
            "p_value":      0.005,
            "verdict":      "Edge Confirmed",
            "per_horizon":  {20: 0.425, 60: 0.679, 125: 0.603, 250: 0.632},
        },
    },
    "minimal": {
        "label":       "Minimal",
        "blurb":       "The single strongest predictor from the univariate screen. Closest to the pure PE anchor.",
        "predictors":  [
            "SPREAD_02Y",
        ],
        "measured": {
            "n":            1,
            "dev_rho":      0.3695,
            "holdout_rho":  0.5216,
            "p_value":      0.005,
            "verdict":      "Edge Confirmed",
            "per_horizon":  {20: 0.434, 60: 0.627, 125: 0.504, 250: 0.471},
        },
    },
    "breadth": {
        "label":       "Breadth Only",
        "blurb":       "Market participation alone. Included as a contrast — it measurably underperforms, and the engine's anchors do the work.",
        "predictors":  [
            "AD_RATIO",
            "REL_AD_RATIO",
            "REL_BREADTH",
            "BREADTH",
            "COUNT",
            "A/(A+D)",
        ],
        "measured": {
            "n":            6,
            "dev_rho":      0.2643,
            "holdout_rho":  0.3695,
            "p_value":      0.005,
            "verdict":      "Edge Confirmed",
            "per_horizon":  {20: 0.292, 60: 0.409, 125: 0.407, 250: 0.42},
        },
    },
}

DEFAULT_PROFILE = "measured"
