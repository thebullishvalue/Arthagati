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

VERSION      = "v2.23.0"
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

# The Measured profile's set — chosen by measurement, not by argument. It was the
# default until v2.18.0, which made it PE Only (DEFAULT_PROFILE below).
#
# Selection protocol (research/): 65 sheet columns -> 37 eligible after
# removing NIFTY-derived columns (a valuation score must not be a function of
# price when it is then scored against price returns) and duplicates of
# columns the app derives itself. Redundant predictors were collapsed by
# correlation cluster (|rho| >= 0.90) to 24 representatives, then greedy
# forward selection maximised out-of-sample Spearman rho against forward
# NIFTY returns on the DEVELOPMENT window only (2006-2021). The holdout
# (2021-2026) played no part in the choice.
#
#   development rho:  previous 12 +0.189  ->  selected 4 +0.334
#   holdout rho:      previous 12 +0.444  ->  selected 4 +0.538  (Aug 2026)
#
# All four are rate and liquidity variables. The breadth family — AD_RATIO,
# REL_AD_RATIO, REL_BREADTH, BREADTH, COUNT — ranked at the bottom of the
# univariate screen (rho +0.10 to +0.14 against +0.29 for SPREAD_02Y) and a
# breadth-only engine scored lowest of every set on the holdout.
#
# Honest caveat: most of the development improvement did not transfer. Against
# markets nothing predicts (random_market.py) no set's holdout edge is
# established, −PE's included, and none beats −PE (see PREDICTOR_PROFILES).
DEPENDENT_VARS: list[str] = [
    'SPREAD_02Y',        # India 2Y minus US 2Y — cross-market policy spread
    'US_TERM_SPREAD',    # US 10Y - 2Y, derived in load_data()
    'CRR',               # Cash reserve ratio — domestic liquidity
    'US02Y',             # US 2-year yield — global rate anchor
]

# Withheld from selection: columns computed from NIFTY's own price history
# (moving averages, RSI, returns, ranges) or by comparing the anchor with it.
# Selecting one would make the score a function of the price it is evaluated
# against. NIFTY50_PB and NIFTY50_DY stay selectable although price moves them
# too: like the PE anchor itself, each sets the price against a fundamental the
# price history does not contain. They are valuation, so they overlap the anchor
# rather than add to it.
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
# hard fault: parse_sheet() refuses the sheet and names the missing column.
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
PCT_HALF_LIFE    = 252    # ~1 trading year;  recency weight for adaptive ECDF
MOOD_SCALE       = 30.0   # maps the normalised signal → mood score
KALMAN_CI_Z      = 1.96   # width of the filter band, in the filter's own standard deviations
KALMAN_HALF_LIFE = 126    # Kalman fading memory half-life (trading days)

# Mood classification bands — fixed, so "Bullish" means the same thing every
# day (VISION.md §6). Sized from the score's realised distribution: over
# 2006-2026 the 1st-99th percentile range is about -49 to +56, so the former
# +/-60 outer band produced zero "Very Bearish" readings in twenty years,
# through both the GFC and the COVID crash.
MOOD_BAND_INNER = 20      # Neutral <-> Bullish / Bearish
MOOD_BAND_OUTER = 45      # Bullish / Bearish <-> Very Bullish / Very Bearish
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
WT_OB_LEVEL_1   = 60        # fallback primary level (drawn at ±)
WT_OB_LEVEL_2   = 40        # fallback secondary level (drawn at ±)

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
# PRECEDENT (the Analogs page)
# ══════════════════════════════════════════════════════════════════════════════
# The page sorts every day into the side of the fixed mood bands above it was
# read in that day and reports what NIFTY did next, by band. Its constants
# live beside its measurement in precedent.py, as Validation's live in
# validation.py. The nearest-neighbour matcher it replaced in v2.15.0
# (SIMILAR_* weights, TRAJ_WINDOW, the backtest scatter's BACKTEST_HORIZON)
# ranked the returns after its matches worse than random past dates; the
# measurement is in precedent.py's module note.

# ══════════════════════════════════════════════════════════════════════════════
# DISPLAY
# ══════════════════════════════════════════════════════════════════════════════

OU_PROJ_SESSIONS = 60    # longest OU path drawn, in SESSIONS: theta is estimated per session
STALE_DATA_DAYS = 4      # calendar-day age before the staleness banner fires

# ══════════════════════════════════════════════════════════════════════════════
# PREDICTOR PROFILES
# ══════════════════════════════════════════════════════════════════════════════
#
# Presets for the sidebar dropdown, each carrying the measurement that
# justifies it. The numbers below were recorded on the reference sheet
# (see PROFILE_MEASUREMENT_CONTEXT) — they are a RECORD, not a live claim.
# p-values are the share of random markets that rank at least as well as the
# sheet does (random_market.py); chance_rho is what those markets average.
# The Validation page re-measures whatever set is actually active.
#
# `predictors = None` means "every eligible column in the loaded sheet",
# resolved at runtime; an empty list means PE alone. Names absent from a sheet
# are dropped with a note rather than causing an error.

PROFILE_MEASUREMENT_CONTEXT: dict = {
    "sheet":         "NIFTY · reference sheet",
    "rows":          5073,
    "span":          "08 Jun 2006 to 24 Dec 2026",
    "holdout":       "from 11 Nov 2021 (1,268 rows)",
    "validated_on":  "+20D, +60D, +125D",
    "descriptive":   "+250D — outside the verdict",
    "baseline_rho":  0.6042,   # -PE alone, no engine, same days
    "measured_date": "24 Dec 2026",
    "markets":       1000,
}

PREDICTOR_PROFILES: dict[str, dict] = {
    "pe": {
        "label":       "PE Only",
        "blurb":       "The anchor with no predictors: the same engine reading PE and Earnings Yield alone. The default, and the baseline to hold the other sets against.",
        "predictors":  [],
        "measured": {
            "n":            0,
            "dev_rho":      0.1170,
            "dev_p":        0.630,
            "holdout_rho":  0.4568,
            "chance_rho":   0.3808,
            "p_value":      0.274,
            "verdict":      "Not Established",
            "per_horizon":  {20: 0.386, 60: 0.549, 125: 0.435, 250: 0.351},
        },
    },
    "measured": {
        "label":       "Measured",
        "blurb":       "Chosen by measurement: greedy forward selection on 2006–2021 alone. Rate and liquidity variables only.",
        "predictors":  [
            "SPREAD_02Y",
            "US_TERM_SPREAD",
            "CRR",
            "US02Y",
        ],
        "measured": {
            "n":            4,
            "dev_rho":      0.2529,
            "dev_p":        0.111,
            "holdout_rho":  0.4547,
            "chance_rho":   0.3108,
            "p_value":      0.121,
            "verdict":      "Not Established",
            "per_horizon":  {20: 0.371, 60: 0.545, 125: 0.448, 250: 0.43},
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
            "dev_rho":      0.2212,
            "dev_p":        0.200,
            "holdout_rho":  0.4080,
            "chance_rho":   0.3314,
            "p_value":      0.288,
            "verdict":      "Not Established",
            "per_horizon":  {20: 0.338, 60: 0.48, 125: 0.407, 250: 0.344},
        },
    },
    "broad": {
        "label":       "Broad",
        "blurb":       "Every eligible column in the sheet. Maximum coverage, most dilution — the engine normalises weights, so weak predictors take weight from strong ones.",
        "predictors":  None,  # resolved at runtime: all eligible columns
        "measured": {
            "n":            37,
            "dev_rho":      0.1712,
            "dev_p":        0.425,
            "holdout_rho":  0.4656,
            "chance_rho":   0.3718,
            "p_value":      0.219,
            "verdict":      "Not Established",
            "per_horizon":  {20: 0.371, 60: 0.569, 125: 0.457, 250: 0.43},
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
            "dev_rho":      0.1068,
            "dev_p":        0.737,
            "holdout_rho":  0.4878,
            "chance_rho":   0.3976,
            "p_value":      0.214,
            "verdict":      "Not Established",
            "per_horizon":  {20: 0.421, 60: 0.607, 125: 0.434, 250: 0.515},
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
            "dev_rho":      0.1272,
            "dev_p":        0.637,
            "holdout_rho":  0.4828,
            "chance_rho":   0.3843,
            "p_value":      0.197,
            "verdict":      "Not Established",
            "per_horizon":  {20: 0.39, 60: 0.585, 125: 0.473, 250: 0.519},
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
            "dev_rho":      0.1483,
            "dev_p":        0.535,
            "holdout_rho":  0.4588,
            "chance_rho":   0.3792,
            "p_value":      0.266,
            "verdict":      "Not Established",
            "per_horizon":  {20: 0.353, 60: 0.556, 125: 0.468, 250: 0.479},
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
            "dev_rho":      0.2335,
            "dev_p":        0.092,
            "holdout_rho":  0.3701,
            "chance_rho":   0.2439,
            "p_value":      0.146,
            "verdict":      "Not Established",
            "per_horizon":  {20: 0.271, 60: 0.444, 125: 0.395, 250: 0.296},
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
            "dev_rho":      0.0981,
            "dev_p":        0.612,
            "holdout_rho":  0.2745,
            "chance_rho":   0.2315,
            "p_value":      0.351,
            "verdict":      "Not Established",
            "per_horizon":  {20: 0.243, 60: 0.342, 125: 0.238, 250: 0.297},
        },
    },
}

DEFAULT_PROFILE = "pe"
