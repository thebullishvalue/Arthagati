# Arthagati · Guide

How the engine is built, the mathematics under it, the data it reads and how it is configured.
The [README](../README.md) is the overview; this is the detail.

## System Architecture

### Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                     DATA INGESTION LAYER                            │
│  Google Sheets (gviz API · env var coords) → CSV parse              │
│  Drop non-trading rows → sort → one row per date → forward-fill     │
│  Derive term spreads · Auto-derive EY from PE                       │
└────────────────────────────┬────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────┐
│   MOOD SCORE PIPELINE (5-Layer Engine)                              │
│   L1: Walk-Fwd Corr · L2: Entropy Weighting · L3: Adaptive Pctile   │
│   L4: OU Normalization · L5: Kalman Smoothing                       │
└────────────────────────────┬────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────┐
│   WAVETREND OSCILLATOR (LazyBear · Mood-Score-driven)               │
│   esa = EMA(Mood, 10) · ci = (Mood − esa) / (0.015 · EMA(|Δ|,10))   │
│   WT1 = EMA(ci, 21) · WT2 = ALMA(WT1, 20) · crossover ▲ / ▼ signals │
└────────────────────────────┬────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────┐
│   ANUMAAN (anumaan.pine v2.8 · Mood-Score-driven)                   │
│   σ from ΔMood² over 5/22/252 · cone = Mood ± q·σ·√10, q learned    │
│   surprise · landing band · trend / ladder / risk / momentum tapes  │
└────────────────────────────┬────────────────────────────────────────┘
                             │
              ┌──────────────┴──────────────┐
              │                             │
              ▼                             ▼
┌──────────────────────────┐  ┌────────────────────────────────────┐
│  SIGNAL VALIDATION       │  │   OUTPUT LAYER                     │
│  (validation.py)         │  │                                    │
│                          │  │   Mood · Anumaan · WaveTrend       │
│  Last 25% of the sheet · │──┤   Diagnostics · Precedent          │
│  random markets ·        │  │   (precedent.py) ·                 │
│  −PE to beat             │  │   Predictor assessment             │
└──────────────────────────┘  └────────────────────────────────────┘
```

---

### Mood Score Pipeline

Five processing layers transform raw market data into a normalised sentiment score:

```
Raw Data ──► L1: Walk-Forward Correlations ──► L2: Entropy Weighting
                                                  │
                                                  ▼
             L5: Kalman Smoothing ◄── L4: OU Normalization ◄── L3: Adaptive Percentiles
                                                  │
                                                  ▼
                                         Mood Score [−100, +100]
                                         + Diagnostics
```

#### Layer 1 — Walk-Forward Correlations
- Exponential-decay-weighted Spearman rank correlation at quarterly checkpoints
- Half-life: `CORR_HALF_LIFE` = 504 days (~2 trading years)
- **Strictly causal**: the statistics applied to segment *k* are estimated on
  data ending at checkpoint *k−1*. The score at time *t* is a function of
  data up to *t* and nothing after it, which `tests/test_engine.py` asserts
  to 1e-9 by cutting and by changing later rows and checking the past does not move.
- Rows before `CORR_MIN_WARMUP` borrow the first checkpoint's statistics and
  are flagged `Is_Warmup`; every evaluation path excludes them
- Weight blending across checkpoints (α ≈ 0.29, HL = 2) prevents discontinuous jumps

#### Layer 2 — Information-Theoretic Weighting
- `weight = |correlation| × (1 − Shannon_entropy)`
- Entropy bins via Freedman-Diaconis rule: `bin_width = 2·IQR·n^{-1/3}`
- Miller-Madow bias correction on entropy estimate
- Noisy/random variables suppressed; structured signals amplified

#### Layer 3 — Adaptive Percentiles
- Decay-weighted empirical CDF over a Fenwick tree of value ranks: **O(N log N)**
- Writing `w_i = exp(-λt)·exp(λi)`, the `exp(-λt)` factor cancels between
  numerator and denominator, leaving a prefix-sum over rank
- Half-life: `PCT_HALF_LIFE` = 252 days (~1 trading year)
- Answers: *"Where is PE today vs recent history?"* — not vs all-time

#### Layer 4 — Ornstein-Uhlenbeck Normalisation
- Models mood as mean-reverting diffusion: `dx = θ(μ − x)dt + σdW`
- Kendall-Marriott-Pope first-order bias correction on AR(1) coefficient
- Per-observation residual RSS (correct under expanding AR(1) coefficients)
- Rescales by stationary std: `(x − μ) / (σ/√2θ) × MOOD_SCALE` → **[−100, +100]**
- **Scope note**: the input is already an expanding z-score, so the stationary
  std is ≈ 1 (measured 1.09) and this layer's effect on the *score* is a few
  percent — the −100…+100 range comes from `MOOD_SCALE`. Layer 4 earns its
  place through the diagnostics it produces (θ, μ, half-life, and the forward
  reversion projection), not through the rescaling.

#### Layer 5 — Kalman Smoothing
- 1D fading-memory Kalman filter (Sorenson-Sacks)
- Harvey (1990) burn-in bootstrap: first 50 obs calibrated from first stable window
- Filter band: `tanh` soft-clip `±KALMAN_CI_Z × √variance` around the **filtered** score. It is the
  filter's uncertainty about its own estimate, not an interval for the score: Mood_Score itself has been
  inside it on about 88% of days. The chart's footer prints the live figure

---

### WaveTrend (Mood-driven)

Port of the WaveTrend oscillator core, with `hlc3` replaced by `Mood_Score`:

```
ap  = Mood_Score
esa = ema(ap, 10)                       // Channel length (n1)
d   = ema(|ap − esa|, 10)
ci  = (ap − esa) / max(0.015 · d, 1e-6) // denominator floored
tci = ema(ci, 21)                       // Average length (n2)
wt1 = tci                               // Wave line
wt2 = alma(wt1, 20, 0.85, 6)            // Signal line
```

| Element | Detail |
|---|---|
| **Source** | `Mood_Score` (engine output) |
| **Signal line** | `ALMA(20, offset 0.85, sigma 6)` — matches `ta.alma` exactly |
| **OB / OS** | **Calibrated from the data** — see below |
| **Crossovers** | Marked when WT1 falls below WT2 above zero, and when it rises above WT2 below zero. The triangle points the way the line turns on screen, in a neutral ink. They are events, not calls: the difference between what NIFTY did after one kind and after the other was not reliable before the holdout (+60D −0.2 pts) or on it (+20D p 0.16, +60D p 0.07) |
| **WT1 − WT2 area fill** | Grey, transparent (zero-baselined) |
| **Y-axis convention** | Reversed (negative on top) to match the Mood Score pane |

**Why the bands are computed, not hardcoded.** The familiar ±80 / ±60 levels
assume `ci` built from `hlc3`. Driven by `Mood_Score` the oscillator has a
different scale: |wt1| empirically peaks near 70 and never reaches 80, so the
primary band was unreachable and roughly 40% of the pane was permanently
empty. The levels are now the 95th and 80th percentiles of |wt1| over the
**full history** — stable across timeframe switches, and slow-moving as data
arrives. `WT_OB_LEVEL_1 / _2` remain as fallbacks for short series.

The first `n1 + n2 = 31` bars are masked while the EMA chain stabilises.

---

### Anumaan (Mood-driven)

[`anumaan.pine`](https://github.com/thebullishvalue/Indicator) asks of a price how far it can go
in the next H bars, and whether that range has held on the chart it is on. `core/anumaan.py`
asks the same of the Mood Score, bar for bar in the script's order. It is checked against the
Indicator terminal's own port of the script: fed the same series (log prices to one, flat
OHLC bars to the other) the two agree to the last digit on every width, miss and tape.

```
Δ      = Mood[t] − Mood[t−1]                           // a change in points, not a log return
σ      = √(0.25·EMA(Δ², 5) + 0.40·EMA(Δ², 22) + 0.35·EMA(Δ², 252))   // from bar 252
cone   = Mood ± q · σ · √H                              // H = 10
u      = (Mood − Mood[t−H]) / (σ[t−H] · √H)             // the surprise
q      ← q · exp(η · (miss − target))                   // settled every bar, η = 0.02
```

| Element | Detail |
|---|---|
| **Cone** | 80% of closes H sessions on should land inside it. q is **learned**: a term for the risk regime and one for the trend state, each side separately (adaptive conformal inference), so no distribution is assumed |
| **Landing band** | The cone drawn H sessions ago, at today's row. A score outside it is a miss |
| **Touch levels** | The script's stops: the upper and lower levels the line should reach within H sessions 20% of the time. On the reversed axis the upper one is the score's low and the lower one its high, each settled on the furthest the score went that way over the horizon |
| **Surprise columns** | Solid when the score left the landing band; coloured when the trend backs the move, neutral when it does not |
| **Colour** | Follows the line on screen, not the score's sign: emerald where the mood line went up the screen (the score fell), rose where it went down (the score rose). Columns, trend and ladder tapes and the Trend card alike. The rest of the app keeps emerald for a bullish score |
| **Signs and words** | Read the screen, as the colours do: +, "up" and "above" are up the screen, where the line goes when the score falls. The pane's ticks, the surprise hover (−u), the TREND and LADDER words, the Trend card (−T) and the Touch levels card's names (upper, lower) all count that way. The engine's series keep the score's sign; the cone and touch levels stay in mood-score points |
| **Tapes** | Trend (63/126/252 sessions, in σ) and the stretch ladder (H/2, H, 2H, 4H) above; risk (rank in its last 500) and risk momentum (over one horizon) below |
| **Y-axis convention** | Reversed, as the Mood Score pane is: a score that fell draws its column upward, and its ticks read + above zero |
| **Where it is drawn** | Its own pane only, between the mood chart and WaveTrend. Nothing is drawn on the mood chart: the cone and touch levels are read as numbers in the **Anumaan Reading** strip |

**What the adaptation changes.** The score is bounded at ±100 and crosses zero, so every move is a
difference in points, never a log or a percentage. It has no open, high or low, so Garman-Klass has
nothing to read and every bar takes the script's own fallback for a bar with no range, the squared
change; the script's rescale to close-to-close variance is then exactly 1. The stops become touch
levels, since nothing is held in a score.

**What is not carried over, and why.** The exposure dial and its proof (there is no position in a
score); the ledger and the pull-back marks (both were measured on forward price returns of stocks,
a claim that does not transfer); the volume profile and VWAP (no volume); the midline (on a score it
is the line itself, H sessions late).

**What is measured, not assumed.** Every claim the script makes was measured on prices. Here only
the calibration is claimed, and it is measured on this series by the same settling that sets the
widths: the **Record** card shows how often the cone held and how often each touch level was reached,
against 80% and 20%, over every settled forecast and over the chart's window.

### Signal Validation

Asks two questions of the score: does it rank what NIFTY does next better than chance, and does it
do so better than the PE ratio it is built on? Nothing is fitted here.

| Element | Detail |
|---|---|
| **Holdout** | The last 25% of the loaded sheet, re-scored on every run. Its start moves forward as rows are added |
| **Statistic** | Mean Spearman rho over 6 contiguous blocks × horizons |
| **Against chance** | The engine, with the active predictors, run on 1,000 **random markets** (below). p is the share that rank at least as well. **One-sided**: the claim is that a high score precedes better returns, so a score that ranks them backwards has no edge however strongly it does it |
| **Against PE** | `−PE`, "cheap is good" with no engine, scored on the same rows and horizons. The margin's p is the share of random markets where the engine leads `−PE` by at least as much |
| **Verdict horizons** | +20D, +60D and +125D, each only when the holdout has ≥10 independent windows of that length. The set is fixed: it used to grow with the sheet, which moved the headline when nothing else had changed |

**Random markets** (`random_market.py`). Each is NIFTY's own daily returns redrawn in 20-day blocks, so its
volatility and drift are real and its past says nothing about its future. PE follows from the price through
the sheet's real earnings, price-to-book and dividend yield move with it, the other predictors stay as they
are, and the engine runs on the result as it does on the sheet.

Until v2.17.0 the null was the score shifted in time. That was wrong for a score like this one. PE falls when
price falls, and inside a block of 200 days a low is only a low if price rose afterwards, so "cheap, then up"
turns up in a market nobody can predict. A shift breaks the tie between the score and price, so the shifted
copies scored about zero and the free part was counted as skill. On the reference sheet random markets average
+0.311 where shifted copies averaged none, and p went from 0.005 to 0.12.

**Measured ahead, not on the page** (`chance.py`, since v2.23.0). Running the engine on 1,000 markets takes a
processor from ten seconds to a few minutes, by profile, and a shared host slows an app down for that. The
results depend little on the day, so each profile's are measured once and shipped in `chance.npz`: a few
statistics per random market, none of the sheet's figures. The score itself is still tested on today's sheet.
A custom set of columns has no shipped results: its verdict reads *Not Tested* until you press **Measure chance
for this set**. The same happens to the profiles once the sheet is about a year (250 rows) longer than the one
measured, or starts on another date. To measure again, after that or after changing the engine or a profile:

```
python tools/measure_chance.py sheet.csv
```

Limits: breadth and VIX move with the real market, not the random one, so the null for sets that lean on them
is approximate. Earnings do not react to the simulated price.

There is **no embargo** between the holdout and the rows before it. Nothing is fitted on those rows,
so nothing can leak into the test; but the development rho's last forward windows do run into the
holdout, so read it as "the earlier rows", not as a clean second test.

| Verdict | Meaning |
|---|---|
| **Edge Above PE** | Beats chance, and beats `−PE` with p ≤ 0.05 |
| **Edge Not Above PE** | Beats chance; ahead of `−PE`, but by no more than luck could give |
| **Edge Below PE** | Beats chance; `−PE` alone does better |
| **Not Established** | The right way round, but p above 0.05: random markets do as well too often to call it an edge. Not the same as disproved |
| **Not Tested** | The right way round, but chance has not been measured for this set of columns |
| **No Edge** | Rho under 0.10, or the wrong way round |
| **Insufficient Data** | No horizon has ten independent windows |

**Result on the reference sheet** (2006-06-08 → 2026-12-24, 2021-11-11 onward (1268 rows), Measured profile;
the default's numbers are in the profile table below):

```
verdict          Not Established
holdout rho      +0.455   (p = 0.121, 1,000 random markets, one-sided)
random markets   +0.311   on average
−PE alone        +0.604   margin −0.149; in random markets −0.199 on average
by horizon       +20D +0.37   +60D +0.54   +125D +0.45   +250D +0.43*
−PE alone        +20D +0.50   +60D +0.73   +125D +0.59   +250D +0.52*
```

**Read it plainly.** The score ranked the right way round, and about two thirds of that rho is what a
market nobody can predict would have given. One random market in eight did as well. The gap to `−PE` says
little either: random markets show a larger one, so it is not evidence that PE alone knows more.

An ablation across the pipeline, **recorded in August 2026**, had shown the layers adding no rank
information (raw rhos, with no null beside them):

| Signal (August 2026) | dev rho | holdout rho |
|---|---|---|
| `−PE` level, no engine | +0.467 | +0.549 |
| PE percentile only (L3) | +0.326 | +0.543 |
| PE+EY percentile base, no predictors | +0.327 | +0.543 |
| Full engine, selected 4 predictors | +0.334 | +0.544 |
| Full engine, all 37 eligible | +0.238 | +0.555 |
| Full engine, breadth only | +0.141 | +0.434 |

What the engine adds is a bounded, comparable score with fixed bands, an equilibrium and half-life,
and a range. It does not add ranking power.

---

### Why Intelligence Mode was removed

v2.8.0 shipped a post-engine ensemble: Optuna tuned a linear combination of
engine outputs into a "Calibrated Conviction" signal. It was removed in
v2.10.0 because measurement showed it **reduces** the signal's out-of-sample
power, on every configuration tested:

| Predictor set | raw Mood Score | fitted ensemble | margin |
|---|---|---|---|
| selected 4 | +1.674 | +1.239 | **−0.436** |
| current 12 | +1.893 | −0.444 | **−2.337** |
| all 37 | +1.753 | +1.363 | **−0.390** |

The mechanism is visible in the weights. Only `mood` carries forward
information (holdout rho +0.31 at 90d); the four MSF components sit between
−0.03 and +0.01. Maximising an information ratio across CV folds rewards
whatever fits in-sample, so the search loaded on the technicals — in the
12-predictor run it assigned `mood` a weight of **−0.37**, inverting its one
useful input.

The quality gate rebuilt in v2.9.0 caught this every time and refused to
activate. A component whose own gate rejects it on every real configuration
is not a feature. The measurement apparatus it was built on — holdout,
a null to compare with — survives as `validation.py`, pointed at the
question the product actually needs answered.

### Precedent (the Analogs page)

`precedent.py`, beside `validation.py`, measures the claim the Mood Score's labels make: a day read Bullish is
followed by better NIFTY returns than a day read Neutral, and a Neutral day by better ones than a Bearish day.
Nothing is fitted.

**Bands.** Each scored day goes to the side of the fixed bands it was read in: Bearish (≤ −20), Neutral, or
Bullish (≥ +20). Very Bullish and Very Bearish count with their side; Very Bearish held 36 days in three
episodes, all in 2007–08, too few to measure alone. Warm-up rows are left out.

**Forward windows.** Mean, median and share up of NIFTY's close-to-close return over the next 20, 60, 125 and
250 sessions (Validation's horizons), the deepest close inside the window, and the share of days that saw a
fall of 10% or more. Each band is set beside **all days over the same history**: the comparison is with the
days around it, not with a forecast.

**The test.** The holdout is Validation's last 25% of rows. A horizon is tested where the holdout holds at
least ten non-overlapping windows, 20, 60 and 125 sessions at most (Validation's verdict horizons); +250D is
shown and marked descriptive. The statistic is the Bullish-minus-Bearish spread over the tested horizons, each scaled by
its spread of returns; its p-value is one-sided, against the same statistic on Validation's random markets.
Markets whose score never spent 20 days on each side have no spread and are left out.
The verdict is **Order Held** when the spread is positive before the holdout and on it at every tested horizon
and p ≤ 0.05; **Insufficient Data** when no horizon can be tested or either side holds fewer than 20 holdout
days; **No Order** when a spread is negative; **Not Established** when the order points the right way but random
markets match it more than 5% of the time.

**Episodes.** A stretch in one band; a break of under 20 sessions continues it, and a stretch of under 5
days in the band is a crossing of the edge, counted in the base rate but not as an episode. Each episode
carries its weight: its share of all the band's days.

**Why the order and not the level.** Read as a level — "days like today returned +X%" — precedent did not
beat the plain historical average robustly in a walk-forward test, on squared error and on CRPS. The bands' own
averages, terciles and quintiles of the score, and terciles of PE raw and spliced lost at all four horizons
(out-of-sample R² −1.6% to −126%). The 100 nearest days by Mood came closest: behind at +20D, level at +60D and
+125D, and ahead at +250D on the pooled score (R² +2.1%) but in only 10 of 16 years. The market's level moves
with the era: in the 2021–2026 holdout every band returned less than before it. The order held (reference
sheet, Measured profile):

| Bullish − Bearish | Before the holdout | Holdout |
|---|---|---|
| +20D | +2.3 pts | +2.4 pts |
| +60D | +7.0 pts | +8.4 pts |
| +125D | +15.1 pts | +13.9 pts |
| +250D (descriptive) | +28.3 pts | +20.4 pts |

One-sided p 0.005 on the holdout. Bearish < Neutral < Bullish held in the outcomes known at 16 of 16
year-ends from 2010 at +60D and longer. On other predictor sets the order is weaker before the holdout,
which is why the page computes its verdict live and never quotes these numbers.

**What it replaced.** Until v2.15.0 the page showed the ten past days nearest today by Mahalanobis distance
over five engine features, blended with 20-day path shape and recency. Rebuilt day by day from what was known
on each day, the matches' forecast ranked what followed at IC −0.047 to −0.056; ten random past dates scored
−0.011 to −0.050, and the Mood Score alone +0.122 to +0.192.

### Regime Detection

Hurst exponent × entropy classifies the score's recent behaviour into four quadrants:

| Regime | Hurst | Entropy | The score has been |
|--------|-------|---------|---------------------|
| **Trending** | high | low | persistent and orderly |
| **Volatile Trend** | high | high | persistent and noisy |
| **Mean-Reverting** | low | low | reverting and orderly |
| **Choppy** | low | high | reverting and noisy |

The labels describe the score, not a strategy. Whether the score ranks returns better in one regime
than another was measured, and the ordering flipped between the rows before the holdout and those
on it (Volatile Trend went from worst to best), so no regime is a reason to trust it more. The two
cards beside the label use the label's own rule, so they cannot contradict it.

**Thresholds are relative and causal.** Both axes are split at their own
*expanding median*, not at a fixed constant:

- The theoretical `H = 0.5` random-walk boundary does not apply. Hurst is
  measured on the mood score — a smoothed composite of percentiles — where
  ~84% of observations sit above 0.5 and the upper quartile pins to the 0.99
  clip. A 0.5 split assigned nearly everything to "trending" and the four
  quadrants collapsed to one (measured: 887 / 864 / 136 / 113).
- The threshold was previously the median of the *whole* series, so a regime
  label depended on data from after the point it described. An expanding
  median uses only observations up to and including each row.

So **"Trending" means persistent relative to this series' own history**, not
`H > 0.5` in the absolute sense. Classification is withheld (`Unknown`) until
`REGIME_MIN_HISTORY` observations are available.

Regime is a **diagnostic only** — it never feeds the score or the OU horizon.

## Mathematical Primitives

Pure-NumPy functions with single callsites:

| Function | Layer | Purpose |
|----------|-------|---------|
| `exponential_decay_weights` | L1 | Recency weighting |
| `weighted_spearman` | L1 | Robust rank correlation with decay |
| `shannon_entropy` | L2 | Freedman-Diaconis bin-width entropy estimation |
| `adaptive_percentile` | L3 | O(N log N) Fenwick-tree decay-weighted CDF |
| `kalman_filter_1d` | L5 | Fading-memory filter with burn-in bootstrap |
| `rolling_hurst` | Diagnostics | DFA-1 with minimum 4-segment guard |
| `rolling_entropy` | Diagnostics | Market disorder measurement |
| `detect_regime_transitions` | Diagnostics | Hurst × Entropy quadrant classification |
| `_calculate_wavetrend_impl` | WaveTrend | WaveTrend oscillator on Mood Score |
| `wavetrend_bands` | WaveTrend | Empirically calibrated OB/OS levels |
| `core.anumaan.run` | Anumaan | anumaan.pine's engine on the Mood Score: risk, learned widths, ladder, tapes |
| `core.anumaan.record` | Anumaan | The cone's and touch levels' calibration over any span of rows |
| `precedent.build` | Precedent | What followed each band, the order's holdout test, the episodes |

Plus internal helpers: `_hurst_dfa` (DFA implementation), `sigmoid`
(overflow-safe normalisation), `rolling_mean_fast` (O(N) cumsum-based),
`zscore_clipped` (NaN-aware rolling z-score).

## Data Schema

### Source Columns (Google Sheet)

| Category | Columns |
|----------|---------|
| **Index** | `DATE`, `NIFTY` |
| **Valuation Anchors** | `NIFTY50_PE`, `NIFTY50_EY`, `NIFTY50_DY`, `NIFTY50_PB`, `PE_DEV`, `EY_DEV` |
| **Breadth** | `AD_RATIO`, `REL_AD_RATIO`, `REL_BREADTH`, `BREADTH`, `COUNT` |
| **India Macro** | `IN10Y`, `IN02Y`, `IN30Y`, `INIRYY`, `REPO`, `CRR` |
| **US Macro** | `US02Y`, `US10Y`, `US30Y`, `US_FED` |

### Derived Columns (computed in-app)

| Column | Formula | Purpose |
|--------|---------|---------|
| `IN_TERM_SPREAD` | `IN10Y − IN02Y` | India yield curve slope — inverted = recession signal |
| `US_TERM_SPREAD` | `US10Y − US02Y` | US yield curve slope — every US recession since 1960 preceded by inversion |
| `NIFTY50_EY` | `(1 / NIFTY50_PE) × 100` | Auto-derived if sheet column is empty or constant |
| `WT1`, `WT2` | (engine) | Indicator outputs added to the engine-output dataframe |
| `AN_*` | (engine) | Anumaan's series (`AN_u` the surprise, `AN_landUp` / `AN_landDn` the landing band, `AN_T` the trend tape, …) |

The app loads **all columns** present in the sheet. Any numeric column
beyond the four anchor keys (`DATE`, `NIFTY`, `NIFTY50_PE`, `NIFTY50_EY`)
is available as a selectable predictor.

## Configuration

### Environment Variables

The Google Sheet coordinates are configured via two environment variables:

```bash
export ARTHAGATI_SHEET_ID="<spreadsheet-id>"
export ARTHAGATI_SHEET_GID="<worksheet-gid>"
```

**Getting your Sheet coordinates:**
1. Open your Google Sheet
2. Copy the **SHEET_ID** from the URL: `docs.google.com/spreadsheets/d/<SHEET_ID>/edit...`
3. The **SHEET_GID** is the `gid` parameter in the URL (usually `0` for the first sheet)

**Sheet access:** the sheet must be set to **"Anyone with the link can view"**.
The gviz endpoint works without authentication.

### Hyperparameters

| Constant | Default | Purpose |
|----------|---------|---------|
| `DATA_TTL` | 3600s | Cache TTL for Sheets fetch |
| `CORR_HALF_LIFE` | 504d | Spearman recency weight decay |
| `PCT_HALF_LIFE` | 252d | Adaptive ECDF recency weight decay |
| `MOOD_SCALE` | 30.0 | OU signal → mood score scaling |
| `KALMAN_CI_Z` | 1.96 | Filter band width, in the filter's own standard deviations |
| `KALMAN_HALF_LIFE` | 126d | Kalman fading memory |
| `CORR_MIN_WARMUP` | 252 | Warm-up length; earlier rows flagged `Is_Warmup` |
| `CORR_REBALANCE_PERIOD` | 63 | Expanding-window rebalance interval |
| `WT_CHANNEL_LEN` | 10 | WaveTrend n1 (channel length) |
| `WT_AVERAGE_LEN` | 21 | WaveTrend n2 (average length) |
| `WT_SIGNAL_LEN` | 20 | WaveTrend ALMA signal-line period |
| `WT_OB_QUANTILE_1 / _2` | 0.95 / 0.80 | Quantiles of \|wt1\| used for the OB/OS bands |
| `WT_OB_LEVEL_1 / _2` | ±60 / ±40 | Fallback bands for short series |
| `ANUMAAN_H` | 10 | Anumaan horizon in sessions (cone, touch levels, ladder) |
| `ANUMAAN_COVER` | 80.0 | Anumaan cone coverage, percent |
| `ANUMAAN_TOUCH` | 20.0 | Anumaan touch-level probability, percent |
| `ANUMAAN_ETA` | 0.02 | Anumaan learning speed |
| `OU_PROJ_SESSIONS` | 60 | Longest OU path drawn, in sessions |
| `HOLDOUT_FRACTION` | 0.25 | Share of history Validation and Precedent test on |
| `VERDICT_HORIZONS` | 20, 60, 125 | Horizons the verdict may use |
| `GATE_MIN_RHO` | 0.10 | Smallest holdout rho worth calling an edge |
| `GATE_MAX_P_VALUE` | 0.05 | Threshold for both tests |
| `MIN_INDEPENDENT_WINDOWS` | 10 | Independent windows a horizon needs in the holdout |

### Predictor Profiles

Sidebar → Model Configuration → **Predictor Profile**. Each preset carries the
out-of-sample measurement that justifies it, so the choice is made against
evidence rather than a name.

| Profile | n | Development ρ | Dev p | Holdout ρ | By chance | p | vs −PE |
|---|---:|---:|---:|---:|---:|---:|---:|
| **PE Only** *(default)* | 0 | +0.117 | 0.63 | +0.457 | +0.381 | 0.27 | −0.147 |
| Measured | 4 | +0.253 | 0.11 | +0.455 | +0.311 | 0.12 | −0.149 |
| Rates & Liquidity | 8 | +0.221 | 0.20 | +0.408 | +0.331 | 0.29 | −0.196 |
| Broad | 37 | +0.171 | 0.42 | +0.466 | +0.372 | 0.22 | −0.139 |
| Valuation & Volatility | 5 | +0.107 | 0.74 | +0.488 | +0.398 | 0.21 | −0.116 |
| Legacy · v2.9 | 12 | +0.127 | 0.64 | +0.483 | +0.384 | 0.20 | −0.121 |
| Classic · v2.8 | 14 | +0.148 | 0.54 | +0.459 | +0.379 | 0.27 | −0.145 |
| Minimal | 1 | +0.233 | 0.09 | +0.370 | +0.244 | 0.15 | −0.234 |
| Breadth Only | 6 | +0.098 | 0.61 | +0.275 | +0.232 | 0.35 | −0.330 |
| **Custom…** | — | — | — | — | — | — | — |

**No profile's holdout edge is established.** By chance is the holdout ρ the same preset averages in 1,000 random
markets; p is the share that did at least as well. `−PE` alone scores +0.604. Measured on the reference sheet:
5,073 rows, 2006-06-08 → 2026-12-24, holdout 2021-11-11 onward (1268 rows), on +20D, +60D, +125D.

**Choose on the development columns.** Picking a profile because its holdout number is highest makes
the holdout part of the choice, and it can no longer test it. Measured leads on development ρ, though it
was chosen on those rows, so its development p flatters it.

**PE Only is the default** (since v2.18.0). It runs the same engine with no predictors: the PE and Earnings
Yield percentile, rescaled and filtered as in every other profile, with Layers 1 and 2 idle. It is the simplest
reading, not the best-measured one: Measured has the lower p on both windows. Every other profile adds
predictors to it.

**These numbers are a record, not a live claim.** They were measured on one
sheet on one date. The Validation page re-measures whatever set is
actually active on whatever data is loaded — that is the number to trust.

**Profiles only match when they resolve completely.** If a sheet is missing
some of a preset's columns, the dropdown reads *Custom…* and the card is not
shown, rather than displaying a five-column measurement beside a two-column
set. Missing names are listed on the card when a preset partially applies.

Choosing a preset applies immediately — it is one discrete choice. Custom
keeps the staging → Apply pattern, because a multiselect fires on every
checkbox and each change would otherwise trigger a full engine recompute.

### Predictor Eligibility

One rule, applied everywhere, matching the conditions the profile figures
were recorded under. A column is offered only if it is:

- not an anchor or index key (`DATE`, `NIFTY`, `NIFTY50_PE`, `NIFTY50_EY`);
- **not derived from NIFTY** — `RSI`, the MA family, `SPREAD90/200`, `OSC`,
  and the sheet's precomputed `COR.`/`DEV` pairs are withheld. A valuation
  score built partly from price, then scored against price returns, would
  measure price predicting itself. `NIFTY50_PB` and `NIFTY50_DY` move with price too and are
  allowed: like the PE anchor, they set price against a fundamental that the price history does not
  contain. They overlap the anchor rather than add to it;
- not a duplicate of something `load_data()` derives (`IN_YC (10-2)` and
  `US_YC (10-2)` duplicate the derived term spreads);
- populated in ≥60% of rows and carrying ≥10 distinct values.

On the reference sheet this takes 65 numeric columns down to 37. The Drivers page ranks those 37
and lists the other 28 with the rule each one fails.

## Key Features

### Engine-Output Session Cache
`mood_df` is cached in `st.session_state`, keyed by a hash of every value the engine reads and the
predictor set. Switching page or window does not re-run the engine; a revised cell, even in today's
row, does.

### Loading, and When It Fails
Rows without a readable date or a NIFTY close are dropped, rows are sorted, a repeated date keeps its
later row, and only then are gaps in the other columns carried forward. A sheet without `DATE`,
`NIFTY` or `NIFTY50_PE` is refused with the missing column named. A failed load is never cached: the
rail stays up, and **Refresh data** (or any rerun) tries again.

### OU Path
The dotted line past the last close is what the fitted Ornstein-Uhlenbeck model implies:
`E[mood(t+n)] = μ + (mood_current − μ) · exp(−θ · n)`, with *n* in sessions. It is drawn a seventh of
the window ahead, 60 sessions at most. It is not a tested forecast: at 60 sessions its error was 2%
smaller than assuming no change.

### Data Staleness Warning
If the most recent data point is more than `STALE_DATA_DAYS` (4) calendar
days old, an amber callout reports the gap. The threshold clears a normal
weekend without firing.
