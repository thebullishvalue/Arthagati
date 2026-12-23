# Analogs study: do the matched episodes say what happens next?

Two parts. Part 1 (sections 1–7) tests the Analogs page as it stood in v2.13.14. Part 2 (sections 8–11) asks what a
valuation regime can claim instead; v2.15.0 rebuilt the page on its answer.

**Data:** the reference sheet, 5,058 rows, 2006-06-08 → 2026-12-03. Engine: v2.13.14 (`a4858ba`), Measured profile.
**Method:** walk-forward. On every trading day from 2009-11-13 (4,212 days) the analogs the page would have shown that
day were rebuilt from data known that day, and their forecast compared with what NIFTY did next.
- The engine is causal: re-run on the sheet cut at a date, every value up to it matches (differences about 1e-12).
- The rebuilt matcher returns the same 10 dates as the app's `find_similar_periods` on 5 test days from 2011 to 2026.
- Holdout: 2021-10-26 onward, as in `validation.py`. IC is the Spearman rank correlation of forecast and outcome.

## 1. What the page does today

- **The match:** 5 features (Mood Score, Mood volatility, NIFTY 14-day change, Hurst, entropy), scored as Mahalanobis
  distance 55%, 20-day Mood path shape 35%, recency 10%. The top 10 are kept, at least 20 trading days apart.
- **The read-out:** the median NIFTY return after those 10 dates at +5, +20, +60 and +90 days, and the share positive.
- **No test of the analogs exists.** The page's "Full-Sample Backtest" correlates the Mood Score with forward returns.
  It never tests the analogs.

## 2. Do the analogs forecast anything? No.

| Horizon | App analogs IC | Random dates (20 draws) | Mood Score itself |
|---|---|---|---|
| +5D | −0.001 | +0.001 (−0.023 … +0.031) | +0.057 (15/17 yrs, t 5.1) |
| +20D | −0.047 | −0.011 (−0.035 … +0.030) | +0.122 (16/17 yrs, t 6.1) |
| +60D | −0.042 | −0.028 (−0.056 … −0.002) | +0.177 (16/17 yrs, t 7.2) |
| +90D | −0.056 | −0.050 (−0.071 … −0.018) | +0.192 (15/17 yrs, t 5.4) |

- At +20D the app's analogs score below all 20 random draws.
- The Mood Score is one of their five inputs, and on its own it ranks future returns well. The matcher dilutes it.

## 3. Does the "% positive" it shows happen? The relationship runs backwards.

| Stated share positive | Realised at +20D | Realised at +60D | Realised at +90D |
|---|---|---|---|
| under 30% | 77% | 72% | 58% |
| 30–50% | 62% | 70% | 77% |
| 50–70% | 61% | 67% | 67% |
| 70–90% | 58% | 61% | 66% |
| 90%+ | 55% | 61% | 61% |
| any day | 61% | 65% | 67% |

- **Higher stated share, lower outcome.** The more confident the analogs looked, the worse NIFTY did.
- **Brier skill against the plain historical share of up-moves:** −0.12 to −0.13, worse in 14–15 of 17 years.
- **Range:** the realised outcome fell inside the analogs' worst-to-best range 88–90% of the time. Ten draws from the
  right distribution would give 82%, so the range is too wide. It holds because it is wide, not because it is right.
- **Forecast error:** the analogs' mean return is worse than the historical average known that day.
  - Out-of-sample R² is −18%, −22% and −25% at +20D, +60D and +90D.
  - They lose in 14 of 17 years.

## 4. The "Similarity %" on the cards

- **It is relative, not absolute.** It is 1 − distance ÷ the distance to the farthest day in history, blended with
  path shape and recency.
- **So it is almost always high:** median 79%, and 73–84% across days, however good the match.
- **The matches aren't close in valuation:** they sit a median 8.6 Mood points from today. The 10 nearest by Mood
  alone sit 0.2 points away.

## 5. What would give analogs an edge? Tested walk-forward

Nine feature sets × 10, 30 and 100 matches were tested on every 5th day, with z-scored distance, the app's pool and
20-day separation. The bar is the Mood Score's own rank.

| Feature set | Best result vs the Mood Score's rank |
|---|---|
| App's 5 features | worse in every year count (t −3.0 to −5.3) |
| Mood only, 10 / 30 / 100 matches | worse (t −1.9 to −4.5) |
| Mood + trend, momentum, drawdown, volatility or 14D change | at +20D, 100 matches: parity at best (9–11/17 yrs, t −1.3 to +0.4); at +60D and +90D worse |
| Price state only (trend, momentum, volatility) | +20D, 100 matches: parity (12/17, t −0.1); +60D and +90D worse |
| Mood decile base rate (all past days in today's decile) | worse (0–3/17 yrs, t −3.3 to −4.7) |

- **None passes the earlier rule** (better in most years, t ≥ 2).
- **More matches help only in one way:** the forecast approaches the Mood Score's own rank, and never passes it.
- **Probabilities:** the best-built versions, 100 Mood-nearest matches or a walk-forward logistic model on Mood, only
  tie the historical share of up-moves (Brier skill about 0). They mis-state the extremes.
- **Return size:** no version beats the historical average on squared error in most years.
- **Why:**
  - **The information is a smooth, one-way link with valuation**, and the Mood rank already uses all of it.
  - **Ten, or even a hundred, past episodes add the noise of their own years.** A +60D return has a standard deviation of
    about 8 points, while valuation shifts the expected return by 2–3 points.

## 6. Where the edge is

Realised mean forward return by Mood tercile, with terciles set on data known that day:

| | Expensive | Middle | Cheap | All days |
|---|---|---|---|---|
| +20D, dev | +0.30% | +1.30% | +1.32% | +0.99% |
| +20D, holdout | −1.12% | −0.33% | +1.11% | +0.64% |
| +60D, dev | +1.44% | +4.08% | +3.17% | +2.91% |
| +60D, holdout | −3.75% | −0.17% | +2.85% | +1.69% |
| +90D, dev | +2.10% | +6.47% | +4.45% | +4.35% |
| +90D, holdout | −5.49% | −0.03% | +4.50% | +2.71% |

- **Expensive states trail in both periods, at every horizon.** Middle and cheap are close in the development years.
- **The holdout's expensive sample is small:** 100 days, essentially one episode.
- **The edge is the valuation regime, not the particular matched days.**

## 7. Minor defect

The path-shape comparison uses today's 20 days including today, but each candidate's 20 days excluding the candidate
day, so the paths are offset by one day. It does not change the verdict.

# Part 2: what a valuation regime can claim

The same walk-forward, holdout and engine. A regime is a label known on the day: the app's fixed Mood bands, terciles
or quintiles of the Mood known that day, terciles of PE (raw, and spliced at the 2021-03-31 break), or the 100 past
days nearest by Mood (20 days apart).

## 8. As a level, no regime forecast beats the historical average robustly

The forecast is the distribution of forward returns of past days in today's regime, using only outcomes known that
day. It is scored against the same distribution over all past days (the plain historical average), on every day
from 2009-11-13 (`a08_regime.py`, `a09_score.py`; `a09_step1.out`).

| Regime | +20D R²os | +60D | +125D | +250D |
|---|---|---|---|---|
| Mood bands ±20/±45 (5) | −2.6% | −10.7% | −70.4% | −97.8% |
| Mood bands ±20 (3) | −2.0% | −8.0% | −67.8% | −97.9% |
| Mood terciles | −3.1% | −12.4% | −62.9% | −90.0% |
| Mood quintiles | −2.8% | −19.6% | −100.8% | −126.3% |
| PE terciles, raw | −1.6% | −8.8% | −41.2% | −84.9% |
| PE terciles, spliced | −2.7% | −9.3% | −42.6% | −85.5% |
| 100 nearest by Mood | −4.4% | −0.5% | −1.0% | +2.1% |

- **On CRPS** (the whole distribution) every regime loses too, except the 100 nearest at +250D: +0.012 pooled, but
  ahead in only 10 of 16 years (t −0.24). At that horizon it does not rank outcomes (IC −0.026).
- **PE terciles win inside the holdout only:** CRPS skill +0.007 to +0.039 at +20D to +125D on it, −0.012 to −0.177
  before it.
- **None passes the study's rule** (better in most years, t ≥ 2).
- **Why:** the market's level moved with the era. Every band returned less in the holdout than before it (section 9),
  so a base rate from the past over-forecasts whichever regime today is in.

## 9. As an order, the bands hold

Mean forward return by band, Measured profile (`a11.out`, `a13.out`):

| Horizon | Before the holdout: Bearish / Neutral / Bullish | Holdout: Bearish / Neutral / Bullish |
|---|---|---|
| +20D | +0.0% / +1.1% / +2.3% | −1.3% / −0.3% / +1.2% |
| +60D | +0.4% / +2.9% / +7.4% | −5.5% / +0.3% / +2.9% |
| +125D | +0.4% / +5.7% / +15.5% | −7.7% / +1.1% / +6.2% |
| +250D | −1.5% / +13.1% / +26.8% | −5.9% / +0.7% / +14.5% |

Bullish minus Bearish, with a one-sided p against 200 circular shifts of the band labels within each window
(`a14_null.py`; the shift keeps how long bands last and how returns cluster):

| Horizon | Before the holdout | Holdout |
|---|---|---|
| +20D | +2.3 pts (p 0.048) | +2.4 pts (p 0.100) |
| +60D | +7.0 pts (p 0.014) | +8.4 pts (p 0.002) |
| +125D | +15.1 pts (p 0.002) | +13.9 pts (p 0.008) |
| +250D | +28.3 pts (p 0.002) | +20.4 pts (p 0.002) |

- **Stable through time:** read from the outcomes known at each year-end 2010–2025, Bearish < Neutral < Bullish held
  at 15 of 16 year-ends at +20D, and 16 of 16 at +60D, +125D and +250D.
- **Against a causal benchmark** (`a10.out`): measured against the history's average known that day, Bearish days
  trailed in both periods at every horizon (−1.9 / −8.5 pts at +60D, before / on the holdout). Bullish days led
  before the holdout (+3.7 pts) and only matched that benchmark on it (−0.1). The benchmark over-forecast the holdout
  for every band, which is why the page compares each band with all days **over the same history**.
- **The deepest-fall ordering is weaker** and not robust, so the page shows it only in its detail table.

## 10. Episodes, and who carries the base rate

A run in one band, with breaks of under 20 sessions bridged (`a11.out`):

| Band | Days | Episodes | Before holdout | Holdout |
|---|---|---|---|---|
| Bearish (≤ −20) | 1,056 | 15 | 13 | 2 |
| Neutral | 2,235 | 24 | 17 | 7 |
| Bullish (≥ +20) | 1,515 | 15 | 11 | 4 |

- **Very Bearish** (≤ −45) is 36 days in 3 episodes, all in 2007–08, so the outer bands are counted with their side.
- **One stretch dominates Bullish:** 12 Apr 2021 → 26 Jun 2024 holds 736 of the 1,515 Bullish days (49%).
- **The holdout is thin on two sides:** 2 Bearish and 4 Bullish episodes. The shifted-band test allows for how long
  bands last, but each side rests on a few events.
- The app treats a stretch of under 5 days as a crossing of the band edge, not an episode, so its counts are a little
  lower (Bullish 13, Bearish 14).

## 11. Other profiles, and what v2.15.0 built

The order is weaker before the holdout on the other predictor sets (`a13.out`, `a14.out`). The app's own verdict on
each (`a15_verdicts.py`, `a15.out`) needs the spread positive before the holdout and on it at every tested horizon
(+20D, +60D, +125D), and p ≤ 0.05 against 200 shifted band series, with the statistic pooled over those horizons.

| Profile | Verdict | p |
|---|---|---|
| Measured | Order Held | 0.005 |
| Rates & Liquidity | Order Held | 0.025 |
| Broad | Order Held | 0.035 |
| Legacy · v2.9 | No Order | 0.055 |
| Classic · v2.8 | No Order | 0.100 |
| Valuation & Volatility | No Order (negative before the holdout at +20D and +60D) | 0.194 |
| Breadth Only | No Order | 0.318 |
| Minimal | Insufficient Data (no Bearish day in the holdout) | — |

**What v2.15.0 built.**
- `precedent.py`, beside `validation.py`, computes the band order live, on whatever profile produced the score.
- The Analogs page reads in the house order:
  1. Trust: the verdict strip.
  2. Anchor: today's band against all days.
  3. State: today's stretch, described, not tested.
  4. Events: the band's episode log, with each episode's weight.
  5. Detail: the band tape, the table and the method.
- The nearest-neighbour matcher and its constants are removed.

The first v2.15.0 docs said every level forecast lost at every horizon. That overstated section 8's 100-nearest
result; the docs now say what was measured.

# Scripts

All in `analogs/`. Run each from that folder: inputs and outputs are relative paths, and `.pkl` files are not
committed (see `.gitignore`).

**Engine.** Every script loads the app through `basket/common.py`, so set `ARTHAGATI_LOCAL_CSV` (the sheet) and
`ARTHAGATI_REPO`:
- **v2.13.14** (`a4858ba`) for every script but `a15_verdicts.py`. It is the last engine with the matcher
  (`find_similar_periods`, `mahalanobis_distance_batch`), and its Mood Score is the one studied. This branch's
  v2.14.0 engine changes the score.
- **v2.15.0 or later** (main) for `a15_verdicts.py`, which needs `precedent.py`.

```bash
git worktree add ../arthagati-v2.13.14 a4858ba
export ARTHAGATI_REPO=$(cd ../arthagati-v2.13.14 && pwd)
```

| Step | Script | Writes | What it does |
|---|---|---|---|
| 1 | `a01_engine.py` | `engine_main.pkl` | Engine run, Measured; causality check on the sheet cut at two dates (max diff about 1e-12) |
| 1 | `pe.py` | `pe.pkl` | DATE, NIFTY and PE, row-aligned with the engine frame |
| 1 | `a12_profiles.py` | `profiles.pkl` | The engine on every profile and on the anchor alone |
| 2 | `a02_verify.py` | — | The replica matcher in `acommon.py` against the app's `find_similar_periods` on 5 days |
| 2 | `a03_walk.py` | `walk.pkl` | The walk-forward: the app's analogs on every day, with random and Mood-nearest references |
| 2 | `a04_eval.py` | `a04.out` | IC, calibration of the stated share positive, range and error (sections 2–3) |
| 2 | `a05_grid.py` | `grid.pkl`, `a05.out` | Feature sets × number of matches, every 5th day (section 5) |
| 2 | `a06_prob.py` | `a06.out` | Probability forecasts and the logistic reference (section 5) |
| 2 | `a07_size.py` | `a07.out` | Return size, Mood terciles, the Similarity % (sections 4 and 6) |
| 3 | `a08_regime.py [step]` | `regime_step{step}.pkl` | Regime forecasts, walk-forward, every `step`-th day (default 1) |
| 3 | `a09_score.py <pkl>` | `a09_step1.out`, `a09_step2.out` | Proper scores against the historical average (section 8) |
| 3 | `a10_tilt.py` | `a10.out` | Each regime's excess over the history's average known that day (section 9) |
| 3 | `a11_episodes.py` | `a11.out` | Episodes, band means, deepest falls (sections 9–10) |
| 3 | `a13_robust.py` | `a13.out` | Band order on every profile, before the holdout and on it |
| 3 | `a14_null.py` | `a14.out` | Spreads, the shifted-band null, the year-end order (section 9) |
| 4 | `a15_verdicts.py` | `a15.out` | The app's verdict per profile (section 11); needs v2.15.0+ |

Re-run from this branch, `a01` and `pe` rebuild the study's caches exactly, `a02` finds the replica identical to the app on all 5 days, and `a11`, `a13` and `a14` reproduce their committed outputs exactly.
