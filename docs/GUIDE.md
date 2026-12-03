# Arthagati · Guide

How the engine is built, the mathematics under it, the data it reads and how it is configured.
The [README](../README.md) is the overview; this is the detail.

## System Architecture

### Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                     DATA INGESTION LAYER                            │
│  Google Sheets (gviz API · env var coords) → CSV parse              │
│  Forward-fill NaN · Derive term spreads · Auto-derive EY from PE    │
└────────────────────────────┬────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────┐
│   MOOD SCORE PIPELINE (5-Layer Engine)                              │
│   L1: Walk-Fwd Corr · L2: Entropy Weighting · L3: Adaptive Pctile   │
│   L4: Probit Scale · L5: Kalman Smoothing                           │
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
│  25% holdout · 90-day    │──┤   Diagnostics · Similar Periods    │
│  embargo · permutation   │  │   Backtest · Correlation Analysis  │
│  null · −PE baseline     │  │   Predictor assessment             │
└──────────────────────────┘  └────────────────────────────────────┘
```

---

### Mood Score Pipeline

Five processing layers transform raw market data into a bounded sentiment score:

```
Raw Data ──► L1: Walk-Forward Correlations ──► L2: Entropy Weighting
                                                  │
                                                  ▼
             L5: Kalman Smoothing ◄── L4: Probit Scale ◄── L3: Adaptive Percentiles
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
  data up to *t* and nothing after it, which a regression test asserts to
  1e-9 by perturbing future rows and checking the past does not move.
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
- Half-life: `PCT_HALF_LIFE` = 1260 days (~5 trading years)
- Answers: *"Where is PE today against its own history?"*, with the last five
  years weighted most. A 1-year memory (v2.13 and earlier) turned the score
  into "PE against the past year", an oscillator; measured on the reference
  sheet the edge rises to a 4-5 year half-life and is flat beyond it
- **The anchor is spliced** across PE methodology breaks (`PE_METHOD_BREAKS`).
  On 2021-03-31 NSE moved NIFTY's PE to consolidated earnings: implied
  earnings jump 20.5% in a day, against a largest other daily move of 8.5% in
  twenty years. History before the break is scaled by that day's jump (×0.830),
  so later rows compare like with like; earlier rows score exactly as before.
  PE shown elsewhere in the app is as the sheet has it

#### Layer 4 — Probit Scale
- The composite is a weighted average of centred percentiles (1 − 2p) in
  [−1, 1]. Read back as a percentile `p = (1 − raw) / 2`, the score is
  `−MOOD_SCALE · probit(p)`, clipped to ±100: how many standard deviations
  PE sits from the middle of its history, × 30
- A fixed map, so it cannot reorder days. Until v2.14.0 this layer was an OU
  rescale whose expanding estimates (μ = a/(1 − b) at b ≈ 0.98) drifted within
  a year and added a slow trend to the score; on the reference sheet that
  cost correlation with forward returns in 19 of 20 years
- With predictors, the composite is half anchor and half an *average* of
  predictor percentiles, which pulls it toward the middle: under the Measured
  profile 85% of days read Neutral
- OU is still fitted, to the finished score, as a diagnostic: θ, the
  equilibrium μ in score points, the half-life, and the forward projection

#### Layer 5 — Kalman Smoothing
- 1D fading-memory Kalman filter (Sorenson-Sacks)
- Harvey (1990) burn-in bootstrap: first 50 obs calibrated from first stable window
- Confidence band: `tanh` soft-clip `±KALMAN_CI_Z × √variance` (~95% interval)
- Tight band = confident reading; wide band = system is uncertain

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
| **Crossover signals** | ▲ green when WT1 crosses above WT2 · ▼ red when WT2 crosses above WT1 |
| **WT1 − WT2 area fill** | Cyan, transparent (zero-baselined) |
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

Measures whether the Mood Score carries out-of-sample predictive power.
Nothing is fitted, so there is nothing to overfit.

| Element | Detail |
|---|---|
| **Holdout** | final 25% of history, scored once |
| **Statistic** | mean Spearman rho over 6 contiguous blocks x horizons |
| **Null** | 200 circular shifts of the signal against the same returns |
| **Baseline** | `−PE` — "cheap is good", no engine at all |
| **Power floor** | verdict only at horizons with ≥10 independent forward windows |

Horizons longer than the holdout can support are reported as **descriptive**
and marked `*` in the view — never folded into the verdict. On 20 years of
NIFTY, a 1,264-row holdout supports +20D, +60D and +125D; +250D is shown
but not validated.

**Result on the reference sheet** (NIFTY, 2006-06-08 → 2026-12-03, holdout
from 2021-10-26, Measured profile, v2.14.0):

```
verdict        Edge Confirmed
holdout rho    +0.640   (p = 0.005, 200 permutations)
−PE baseline   +0.624   margin +0.016
by horizon     +20D +0.50   +60D +0.75   +125D +0.67   +250D +0.61*
```

**Read the margin.** The edge is real and significant, and it is almost
entirely the PE anchor. On the same cut the anchor alone (spliced PE, 5-year
memory, probit scale, no predictors) scores +0.611. That cut happens to favour
Measured: averaged over 21 re-cuts of the holdout blocks, every profile scores
below the anchor alone (Measured −0.022, Broad −0.024, Breadth −0.205), and none
is better in most of the twenty calendar years.

The v2.13 ablation (2026-08-18 sheet, 1-year memory, OU rescale):

| Signal | dev rho | holdout rho |
|---|---|---|
| `−PE` level, no engine | +0.467 | **+0.549** |
| PE percentile only (L3) | +0.326 | +0.543 |
| PE+EY percentile base, no predictors | +0.327 | +0.543 |
| Full engine, selected 4 predictors | +0.334 | +0.544 |
| Full engine, all 37 eligible | +0.238 | +0.555 |
| Full engine, breadth only | +0.141 | +0.434 |

Every configuration lands between +0.53 and +0.55. The five layers do not add
rank information over inverting the PE ratio. What they do add is a bounded,
comparable score, a confidence band, an equilibrium and half-life, and regime
context — which is a reasonable product, stated honestly.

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
embargo, permutation null — survives as `validation.py`, pointed at the
question the product actually needs answered.

### Similar Periods Engine

Three-part scoring to find historical analogs:

| Component | Weight | Method |
|-----------|--------|--------|
| **State Match** | 55% | Mahalanobis distance with Ledoit-Wolf OAS shrinkage on 5-feature vector |
| **Trajectory** | 35% | Cosine similarity on least-squares detrended 20-day mood path |
| **Recency** | 10% | Exponential decay (365-day half-life) |

**Minimum separation.** Analogs are selected greedily with a
`SIMILAR_MIN_SEPARATION` = 20 trading-day gap. Adjacent trading days describe
near-identical states, so an unconstrained top-10 routinely collapsed onto two
or three episodes — measured, five of ten inside a 32-row window — while the
UI quoted a median forward return and a hit rate over those ten rows as though
they were ten independent observations. The trailing 90 rows are also excluded,
since they cannot carry a full set of forward returns.

Each match includes forward NIFTY returns at **5D, 20D, 60D, and 90D**.

**Backtest scatter.** Mood Score at T vs NIFTY return at T+`BACKTEST_HORIZON`
(20 days), 70/30 chronological split with a **one-horizon embargo** between
the halves — without it the last 20 training points draw their labels from
inside the test window. Consecutive dots share almost all of their forward
window, so the effective sample is far smaller than the dot count and the
reported coefficients are more certain-looking than they are; the view says so.

### Regime Detection

Hurst exponent × entropy classifies the market into four quadrants:

| Regime | Hurst | Entropy | Strategy Implication |
|--------|-------|---------|---------------------|
| **Trending** | high | low | Momentum strategies work |
| **Volatile Trend** | high | high | Directional with large swings |
| **Mean-Reverting** | low | low | Contrarian / range strategies |
| **Choppy** | low | high | Hardest to trade — reduce size |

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
| `_ledoit_wolf_shrinkage` | Similar Periods | Analytical OAS covariance shrinkage |
| `mahalanobis_distance_batch` | Similar Periods | Shrinkage-regularised state matching |
| `cosine_similarity` | Similar Periods | Least-squares detrended trajectory matching |
| `detect_regime_transitions` | Diagnostics | Hurst × Entropy quadrant classification |
| `_calculate_wavetrend_impl` | WaveTrend | WaveTrend oscillator on Mood Score |
| `wavetrend_bands` | WaveTrend | Empirically calibrated OB/OS levels |
| `core.anumaan.run` | Anumaan | anumaan.pine's engine on the Mood Score: risk, learned widths, ladder, tapes |
| `core.anumaan.record` | Anumaan | The cone's and touch levels' calibration over any span of rows |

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
| `PCT_HALF_LIFE` | 1260d | Adaptive ECDF recency weight decay (~5 years) |
| `MOOD_SCALE` | 30.0 | Score points per standard deviation of the probit scale |
| `MOOD_P_CLIP` | 0.001 | Percentile clip before the probit (\|score\| ≤ ~93) |
| `PE_METHOD_BREAKS` | 2021-03-31 | PE basis changes the anchor is spliced across |
| `PE_BREAK_MIN_JUMP` | 10% | A break is applied only if implied earnings moved more that day |
| `MOOD_BAND_INNER / _OUTER` | 30 / 60 | Bullish/Bearish and Very bands: 1 and 2 standard deviations |
| `KALMAN_CI_Z` | 1.96 | Confidence band width (~95%) |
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
| `CC_OB_LEVEL_1 / _2` | ±100 / ±80 | Calibrated Conviction reference bands |
| `SIMILAR_W_MAHA` | 0.55 | Mahalanobis distance weight |
| `SIMILAR_W_TRAJ` | 0.35 | Trajectory similarity weight |
| `SIMILAR_W_RECV` | 0.10 | Recency decay weight |
| `TRAJ_WINDOW` | 20 | Trajectory comparison window |
| `SIMILAR_ROC_LEN` | 14 | NIFTY rate-of-change period in the analog state vector |
| `OU_PROJ_DAYS` | 90 | OU forward projection horizon |
| `BACKTEST_HORIZON` | 20 | Forward-return horizon for the backtest scatter |
| `SIMILAR_MIN_SEPARATION` | 20 | Minimum trading days between accepted analogs |
| `HOLDOUT_FRACTION` | 0.25 | Share of history withheld from the calibrator |
| `GATE_MIN_HOLDOUT_IR` | 0.25 | Minimum holdout effect size to activate |
| `GATE_MAX_P_VALUE` | 0.05 | Permutation-null threshold |
| `GATE_MIN_INDEPENDENT_WINDOWS` | 10 | Power floor before a verdict is issued |

### Predictor Profiles

Sidebar → Model Configuration → **Predictor Profile**. Each preset carries the
out-of-sample measurement that justifies it, so the choice is made against
evidence rather than a name.

| Profile | n | Holdout ρ | vs −PE | Notes |
|---|---:|---:|---:|---|
| **Measured** *(default)* | 4 | **+0.538** | +0.006 | Greedy forward selection on 2006–2021, holdout scored once |
| Rates & Liquidity | 8 | +0.492 | −0.040 | Thematic: policy rates and the yield curve |
| Broad | 37 | +0.490 | −0.042 | Every eligible column; most dilution |
| Valuation & Volatility | 5 | +0.473 | −0.059 | PB, DY, VIX, USDINR, real yield |
| Legacy · v2.9 | 12 | +0.444 | −0.088 | The v2.9.0 default |
| Classic · v2.8 | 14 | +0.432 | −0.100 | The originally shipped default |
| Minimal | 1 | +0.418 | −0.114 | Strongest single predictor |
| Breadth Only | 6 | +0.324 | −0.208 | Contrast — measurably the weakest |
| **Custom…** | — | — | — | Hand-pick columns (staging → Apply) |

All eight reach `p = 0.005`. Measured on the reference sheet — NIFTY, 4,985
rows, 2006-06-08 → 2026-08-18, holdout 2021-08-05 onward (1,246 rows),
validated at +20D and +60D against 200 circular-shift permutations. The
`−PE` baseline over the same window is **+0.532**.

**These numbers are a record, not a live claim.** They were measured on one
sheet on one date. The Signal Validation view re-measures whatever set is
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
  measure price predicting itself;
- not a duplicate of something `load_data()` derives (`IN_YC (10-2)` and
  `US_YC (10-2)` duplicate the derived term spreads);
- populated in ≥60% of rows and carrying ≥10 distinct values.

On the reference sheet this takes 65 numeric columns down to 37.

## Key Features

### Engine-Output Session Cache
`mood_df` is cached in `st.session_state` keyed by
`(row count, first date, last date, sorted predictor set)`. View
switches, timeframe button clicks, and expander toggles are
**O(150 ms)** — only data refresh / predictor changes / data-age >14d
trigger a full recompute.

### Cross-Session Profile Caching
The Intelligence Mode profile (`profiles/active.json`) is reused across
sessions as long as it remains *fresh*: same predictor count, data end
≤14 days newer than fit time, profile age ≤14 days, **and a grade of
Quality OK** — a profile that failed the gate is never treated as fresh.

> **Multi-user caveat.** `active.json` is a single file shared by every
> session of a deployment. Set `ARTHAGATI_PROFILE_DIR` to isolate it. Reset
> to Defaults is session-scoped and does not delete the shared file, which it
> previously did — removing the calibrated profile for every concurrent user.

### OU Forward Projection
The mood chart extends a dotted line 90 days beyond the last data point
showing the Ornstein-Uhlenbeck expected reversion path, with θ and μ fitted
to the finished score in score points:
`E[mood(t+n)] = μ + (mood_current − μ) · exp(−θ · n)`.

### Kalman Confidence Bands
A translucent band surrounds the mood score line showing ±1.96σ of the
filter's estimate variance. A mood of +40 with tight bands is
fundamentally different from +40 with wide bands.

### Crossover Signals
- **WaveTrend** — bullish (▲ at y=+70) and bearish (▼ at y=−70) WT1/WT2 crossover triangles

### Data Staleness Warning
If the most recent data point is more than `STALE_DATA_DAYS` (4) calendar
days old, an amber callout reports the gap. The threshold clears a normal
weekend without firing.

### Backtest Scatter
Similar Periods view includes a chronological 70/30 train/test scatter
of Mood Score at T vs NIFTY return at T+`BACKTEST_HORIZON` (20 days),
with linear and quadratic fit lines and both Pearson/Spearman correlations
reported.
