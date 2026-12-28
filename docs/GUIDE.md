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
│  2021 earnings switch taken out of PE · US rates a session late     │
└────────────────────────────┬────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────┐
│   MOOD SCORE PIPELINE (5-Layer Engine)                              │
│   L1: Walk-Fwd Corr · L2: Weights           · L3: Adaptive Pctile   │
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
│  Every scored day ·      │──┤   Diagnostics · Precedent          │
│  random markets ·        │  │   (precedent.py) ·                 │
│  PE alone to beat        │  │   Predictor assessment             │
└──────────────────────────┘  └────────────────────────────────────┘
```

---

### Mood Score Pipeline

Five processing layers transform raw market data into a normalised sentiment score:

```
Raw Data ──► L1: Walk-Forward Correlations ──► L2: Weights          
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

#### Layer 2 — Weights
- `weight = |correlation|`, as a share of the set's total
- Until v2.25.0 this was multiplied by one less the entropy of the column's daily changes, meant to hold
  noise down. It rewarded columns that hardly ever change: CRR, the same on 99% of days, took 21% of
  Measured where its correlation earned 13%. Before the holdout the scores ranked no better for it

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
- **Scope note**: the input is already an expanding z-score. On PE Only this layer moves the score by 5
  points on average, 23 at most, and the band on one day in ten
- Its θ and μ are a scale and are not shown. Fitted one session at a time, θ takes day-to-day noise for
  reversion: it said 56 sessions on a score that keeps 62% of its distance after 56. The half-life on the
  page is measured on the score itself (Reversion Path, below)

#### Layer 5 — Kalman Smoothing
- 1D fading-memory Kalman filter (Sorenson-Sacks)
- Harvey (1990) burn-in bootstrap: first 50 obs calibrated from first stable window
- Filter band: `tanh` soft-clip `±KALMAN_CI_Z × √variance` around the **filtered** score. It is the
  filter's uncertainty about its own estimate, not an interval for the score: Mood_Score itself has been
  inside it on 84% of days on PE Only, and 76 to 90% by profile. The chart's footer prints the live figure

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
| **Crossovers** | Found on the whole history, then cut to the window. Marked when WT1 falls below WT2 above zero, and when it rises above WT2 below zero. The triangle points the way the line turns on screen, in a neutral ink. They are events, not calls: the difference between what NIFTY did after one kind and after the other was not reliable before the holdout (+60D −0.2 pts) or on it (+20D p 0.16, +60D p 0.07) |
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
| **Cone** | 80% of closes H sessions on should land inside it. q is **learned**: a term for the risk regime, one for the trend state and one for the score's band, each side separately (adaptive conformal inference), so no distribution is assumed |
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

**The band term** is this app's own (v2.25.0). A score far from its usual level tends back towards it, which a
price does not. Learned without the band, the 80% cone of a Bullish score was missed below 17% of the time and
above 3%, where 10% each was asked; with it, 12% and 7%. Without the term the engine is the script's.

**What is not carried over, and why.** The exposure dial and its proof (there is no position in a
score); the ledger and the pull-back marks (both were measured on forward price returns of stocks,
a claim that does not transfer); the volume profile and VWAP (no volume); the midline (on a score it
is the line itself, H sessions late).

**What is measured, not assumed.** Every claim the script makes was measured on prices. Here only
the calibration is shown, and it is a check, not evidence: the widths are adjusted until the misses come out
as asked, so a shuffled score holds 80% too. What can differ is where it holds, which the card gives by band. The **Record** card shows how often the cone held and how often each touch level was reached,
against 80% and 20%, over every settled forecast and over the chart's window.

### Signal Validation

Asks two questions of the score: does it rank what NIFTY does next better than chance, and does it
do so better than the PE ratio it is built on? Nothing is fitted here.

| Element | Detail |
|---|---|
| **Statistic** | Spearman rho of the score with NIFTY's next returns, over **every scored day at once**, averaged over the horizons |
| **Against chance** | The engine, with the active predictors, run on 1,000 **random markets** (below). p is the share that rank at least as well. **One-sided**: the claim is that a high score precedes better returns, so a score that ranks them backwards has no edge however strongly it does it |
| **Against PE** | PE alone, turned upside down with no engine, scored on the same rows and horizons. The margin's p is the share of random markets where the engine leads PE alone by at least as much |
| **Verdict horizons** | 20, 60 and 125 sessions, each only when the scored days hold ≥10 independent windows of that length. The set is fixed; 250 sessions is shown and not tested |
| **Holdout** | The last 25% of the sheet, ranked inside six blocks. Shown as the recent record, with its own chance and p. Not the verdict |

**What it can find** (`tools/measure_power.py`). Random markets with a pull added: when NIFTY is 20% cheap against its
five-year average PE it earns more until it is not. The share of them in which PE Only comes out at p ≤ 0.05:

| Extra return a year | Every scored day (the verdict) | Holdout blocks (the verdict until v2.25.0) |
|---|---:|---:|
| none | 5% | 5% |
| 5% | 17% | 6% |
| 10% | 38% | 8% |
| 20% | 78% | 13% |

So *Not Established* rules out a very large effect and little else. The blocks were about 200 days long, and
valuation works over years.

**Columns that were picked.** Using every day has a price: a set chosen by how it ranked these returns will rank them
well. Measured and Minimal were chosen so and a custom set could be, so where they beat chance the verdict is *Not a Clean
Pass*. PE Only picks nothing.

**Random markets** (`random_market.py`). Each is NIFTY's own daily returns redrawn in 20-day blocks, so its
volatility and drift are real and its past says nothing about its future. PE follows from the price through
the sheet's real earnings, price-to-book and dividend yield move with it, the other predictors stay as they
are, and the engine runs on the result as it does on the sheet.

Until v2.17.0 the null was the score shifted in time. That was wrong for a score like this one. PE falls when
price falls, and inside a block of 200 days a low is only a low if price rose afterwards, so "cheap, then up"
turns up in a market nobody can predict. A shift breaks the tie between the score and price, so the shifted
copies scored about zero and the free part was counted as skill. The free part is large inside blocks (+0.39 on PE Only's
holdout) and next to nothing when all days are ranked at once.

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

| Verdict | Meaning |
|---|---|
| **Edge Above PE** | Beats chance, and beats PE alone with p ≤ 0.05 |
| **Edge Not Above PE** | Beats chance; ahead of PE alone, but by no more than luck could give |
| **Edge Below PE** | Beats chance; PE alone does better |
| **Not a Clean Pass** | Beats chance, but its columns were chosen, or could have been, on these returns |
| **Not Established** | The right way round, but p above 0.05: random markets do as well too often to call it an edge. Not the same as disproved |
| **Not Tested** | The right way round, but chance has not been measured for this set of columns |
| **No Edge** | The wrong way round |
| **Insufficient Data** | No horizon has ten independent windows |

**Result on the reference sheet** (2006-06-08 → 2026-12-24, 4,821 scored days, PE Only):

```
verdict          Not Established
rho              +0.056   (p = 0.29, 1,000 random markets, one-sided)
random markets   +0.000   on average
PE alone         +0.140
holdout rho      +0.525   (by chance +0.386, p = 0.09)
```

**Read it plainly.** The score ranked the right way round, and three random markets in ten did as well. The PE ratio
alone ranked the whole history better than the engine does, though not by more than chance allows. The large holdout
figure is mostly the free part.

An ablation across the pipeline, **recorded in August 2026**, had shown the layers adding no rank
information (raw rhos, with no null beside them):

| Signal (August 2026) | dev rho | holdout rho |
|---|---|---|
| PE alone, level, no engine | +0.467 | +0.549 |
| PE percentile only (L3) | +0.326 | +0.543 |
| PE+EY percentile base, no predictors | +0.327 | +0.543 |
| Full engine, selected 4 predictors | +0.334 | +0.544 |
| Full engine, all 37 eligible | +0.238 | +0.555 |
| Full engine, breadth only | +0.141 | +0.434 |

What the engine adds is a bounded, comparable score with fixed bands, a half-life,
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

**The test.** It runs over every scored day, at Validation's verdict horizons; 250 sessions is shown and marked descriptive.
The statistic is the Bullish-minus-Bearish spread over the tested horizons, each scaled by its spread of returns; its
p-value is one-sided, against the same statistic on Validation's random markets.
The verdict is **Order Held** when the spread is positive at every tested horizon and p ≤ 0.05; **Not a Clean Pass**
when a set whose columns were picked does that; **Insufficient Data** when no horizon can be tested or either side
holds fewer than 20 days; **No Order** when a spread is negative; **Not Established** when random markets match it more
than 5% of the time. The holdout is shown beside it and not tested: it can hold a single Bearish episode.

**Episodes.** A stretch in one band; a break of under 20 sessions continues it, and a stretch of under 5
days in the band is a crossing of the edge, counted in the averages but not as an episode. Each episode
carries its weight: its share of all the band's days.

**Why the order and not the level.** Read as a level — "days like today returned +X%" — precedent did not
beat the plain historical average robustly in a walk-forward test, on squared error and on CRPS. The bands' own
averages, terciles and quintiles of the score, and terciles of PE raw and spliced lost at all four horizons
(out-of-sample R² −1.6% to −126%). The 100 nearest days by Mood came closest: behind at 20 sessions, level at 60 and
125, and ahead at 250 on the pooled score (R² +2.1%) but in only 10 of 16 years. The market's level moves
with the era: in the 2021–2026 holdout every band returned less than before it. The order is what the page tests, and
it is not established for any profile on the reference sheet (p 0.43 for PE Only, 0.09 for Measured).

**What it replaced.** Until v2.15.0 the page showed the ten past days nearest today by Mahalanobis distance
over five engine features, blended with 20-day path shape and recency. Rebuilt day by day from what was known
on each day, the matches' forecast ranked what followed at IC −0.047 to −0.056; ten random past dates scored
−0.011 to −0.050, and the Mood Score alone +0.122 to +0.192.

### Score Behaviour

Four readings over the mood chart. None feeds the score, and none says where the market goes.

- **Half-life** and **Returns to**: the score regressed on itself 60 sessions earlier, on what was known that day.
- **Filtered score**: Layer 5's reading.
- **Average, 5 years**, beside the whole history's. The score compares valuation with its own past, so after years of
  cheaper readings than before, zero is not the middle of the recent ones. On PE Only the last five years average
  about +19 points. The bands stay fixed; read them beside this.

**The Regime label was removed in v2.25.0**, with the Hurst exponent and the entropy it was made of. On 90 sessions the
Hurst estimate is off by about ±0.16, its spread on the score was that of a shuffled score, and neither figure said
anything about its own value 90 sessions later (correlation −0.04 and +0.09).

## Mathematical Primitives

Pure-NumPy functions with single callsites:

| Function | Layer | Purpose |
|----------|-------|---------|
| `exponential_decay_weights` | L1 | Recency weighting |
| `weighted_spearman` | L1 | Robust rank correlation with decay |
| `adaptive_percentile` | L3 | O(N log N) Fenwick-tree decay-weighted CDF |
| `kalman_filter_1d` | L5 | Fading-memory filter with burn-in bootstrap |
| `reversion_fit` | Diagnostics | Half-life and the level the score returns to |
| `known_at_close` | Loading | US rates a session late, and the spreads made of them |
| `_calculate_wavetrend_impl` | WaveTrend | WaveTrend oscillator on Mood Score |
| `wavetrend_bands` | WaveTrend | Empirically calibrated OB/OS levels |
| `core.anumaan.run` | Anumaan | anumaan.pine's engine on the Mood Score: risk, learned widths, ladder, tapes |
| `core.anumaan.record` | Anumaan | The cone's and touch levels' calibration over any span of rows |
| `precedent.build` | Precedent | What followed each band, the order's test, the episodes |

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
| `NIFTY50_EY` | `(1 / NIFTY50_PE) × 100` | Always worked out from PE; a rank against it is PE's with the sign turned |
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
| `REVERSION_LAG` | 60 | Sessions between a score and the one it is regressed on for the half-life |
| `OU_PROJ_SESSIONS` | 60 | Longest reversion path drawn, in sessions |
| `PE_BREAK_DATE / _RANGE` | 2021-03-31 / 0.70–0.93 | The earnings switch, and the step it must show |
| `MAX_EARNINGS_JUMP` | 0.05 | One-day change in implied earnings that is pointed out |
| `HOLDOUT_FRACTION` | 0.25 | Share of history shown as the recent record |
| `VERDICT_HORIZONS` | 20, 60, 125 | Horizons the verdict may use |
| `GATE_MAX_P_VALUE` | 0.05 | Threshold for both tests |
| `MIN_INDEPENDENT_WINDOWS` | 10 | Independent windows a horizon needs in the scored days |

### Predictor Profiles

Sidebar → Model Configuration → **Predictor Profile**. Each preset carries the
out-of-sample measurement that justifies it, so the choice is made against
evidence rather than a name.

| Profile | n | ρ | By chance | p | Lead over PE | Holdout ρ | Holdout p |
|---|---:|---:|---:|---:|---:|---:|---:|
| **PE Only** *(default)* | 0 | +0.056 | +0.000 | 0.29 | −0.083 | +0.525 | 0.09 |
| Measured | 4 | +0.172 | +0.004 | 0.05 | +0.032 | +0.479 | 0.08 |
| Rates & Liquidity | 8 | +0.128 | +0.002 | 0.10 | −0.012 | +0.448 | 0.19 |
| Broad | 37 | +0.088 | +0.003 | 0.20 | −0.052 | +0.479 | 0.19 |
| Valuation & Volatility | 5 | +0.069 | +0.003 | 0.26 | −0.071 | +0.539 | 0.09 |
| Legacy · v2.9 | 12 | +0.074 | +0.002 | 0.25 | −0.066 | +0.498 | 0.16 |
| Classic · v2.8 | 14 | +0.074 | +0.002 | 0.25 | −0.066 | +0.462 | 0.26 |
| Minimal | 1 | +0.081 | +0.007 | 0.22 | −0.058 | +0.353 | 0.20 |
| Breadth Only | 6 | +0.053 | −0.000 | 0.27 | −0.086 | +0.319 | 0.15 |
| **Custom…** | — | — | — | — | — | — | — |

**No profile has an established edge.** ρ ranks every scored day; by chance is what the same preset averages in 1,000
random markets, and p the share that did at least as well. PE alone scores +0.140. Measured on the reference sheet:
5,073 rows, 2006-06-08 → 2026-12-24, over 20, 60 and 125 sessions. Measured's 0.049 is not a clean pass: its columns were chosen
on the rows before the holdout, and it is the lowest p of nine.

**PE Only is the default** (since v2.18.0). It runs the same engine with no predictors: the PE and Earnings
Yield percentile, rescaled and filtered as in every other profile, with Layers 1 and 2 idle. It is the simplest
reading, and the only one with nothing picked. Every other profile adds predictors to it.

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
later row, and only then are gaps in the other columns carried forward. A missing PE, or one that is
not above zero, is worked out from the day's close and the last known earnings; if that is the newest row,
or its earnings jump by more than 5% in a day, a notice says so. A sheet without `DATE`,
`NIFTY` or `NIFTY50_PE` is refused with the missing column named. A failed load is never cached: the
rail stays up, and **Refresh data** (or any rerun) tries again.

### The Sheet's PE in March 2021
On 31 March 2021 the sheet's PE falls 16% with the price down 1%: NSE's switch from standalone to consolidated
earnings. Every PE before that day is multiplied by the day's own step (0.830), so the switch does not read as a cheap
market. One number moves no rank, so no earlier score changes. A sheet without the step is left as it is.

### US Rates, a Session Late
A US yield carries the US day's date, and that day ends hours after NSE's. The engine and the tests use US yields, the
Fed rate and the spreads made of them one session late. The tape shows them as the sheet has them.

### Reversion Path
The dotted line past the last close closes half the distance to the score's usual level every half-life
(Score Behaviour). It steps in NSE sessions, a seventh of the window ahead, 60 at most. It describes the score's drift
and is not a forecast of NIFTY: 60 sessions out its error was 9% smaller than assuming no change on PE Only and 3% on
Measured, where the one-session OU fit it replaced was 7% better and 6% worse.

### Data Staleness Warning
When the sheet ends more than `STALE_AFTER` (3, in `ui/format.py`) trading sessions ago, an amber box says so. The badge beside
the price turns to STALE on the same count, so a weekend or a holiday sets off neither.
