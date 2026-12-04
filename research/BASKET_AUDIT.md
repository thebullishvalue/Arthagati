# Arthagati predictor basket: audit

**Data:** your sheet only. 5,058 rows, 2006-06-08 to 2026-12-03.
**Method:** the app's own scoring (`validation.py`): the mean Spearman correlation with forward NIFTY returns over six blocks. Development period runs to 2021-10-25. The holdout is the last 25% (2021-10-26 onward, 1,264 rows), validated at 20 and 60 sessions.
**Engine:** a research copy that reproduces the app's Mood Score to within 1e-13, so thousands of variants could be scored. **No code in the app was changed.**

## Verdict

1. **No predictor basket has a measured edge beyond the PE anchor.** Every profile, and every one of the 37 eligible predictors, was compared with the same engine run on PE alone. Nothing beats it consistently in both the development years and the holdout.
2. **Breadth Only and Minimal are measurably worse than PE alone.** So is the whole breadth family of 16 columns, which loses on every partition of both periods (yearly t from −2.1 to −6.1).
3. **"Measured", the current default, is overfit.** It beats PE alone in 32 of 32 development partitions and in only 4 of 21 holdout partitions. Re-running its selection method walk-forward loses to PE alone out of sample at 5 of 7 origins.
4. **The real edge is in the PE anchor itself, and the engine loses part of it.** Raw −PE beats the engine's PE-only score in 21 of 21 holdout partitions and 17 of 20 years (t = 3.9). That loss happens outside the basket.

## 1. How predictors enter the score (the logic)

- The pre-OU score is **50% PE percentile + 50% predictor block** (a 1-year half-life percentile).
- Each predictor's **sign and weight** come from its decay-weighted Spearman correlation with **PE, measured at the same time**, times (1 − entropy).
- No predictor is ever chosen, signed or weighted by its relationship with **forward returns**. A predictor gets weight for *looking like PE*, not for predicting NIFTY.
- The EY anchor is 100/PE, so it has the same ranks. The two "anchors" are one anchor counted twice.
- With zero predictors the engine produces a flat zero, because its strength sums are zero. So PE alone cannot be selected today.

## 2. Data integrity

| Finding | Evidence | Effect |
|---|---|---|
| **INDIAVIX and USDINR are frozen** | No change since 2026-05-18 and 2026-05-15; 138 and 139 rows forward-filled | Any profile using them reads stale data |
| **PE methodology break** | 2021-03-31: PE −17.9% while NIFTY −1.0% (NSE moved to consolidated earnings). Splice factor 0.830 | PE looks "cheap" for about a year afterwards. Splicing lifts the PE-only holdout from 0.479 to 0.534 |
| **PB break** | 2023-09-29: PB −21.9% while NIFTY +1.7%. Splice factor 0.768 | Inside the holdout. It is the entire source of PB's apparent edge |
| **DY is noisy** | 18 one-day jumps over 8% that NIFTY doesn't explain | Step updates, not market information |
| **Policy series are step functions** | CRR: 35 changes in 20 years (flat 2013–2020). REPO: 53, US_FED: 43, RATE_SPREAD: 95 | Few independent moves, so their correlations rest on a handful of episodes |
| **Breadth family is one series 16 times** | AD_RATIO and A/(A+D) rank-correlate at 0.9999; the rest are 2–21-day averages of breadth | One participation signal counted up to 16 times |
| Release timing: **clean** | CPI (INIRYY) changes on the 12th–15th (release dates); REPO and US_FED on decision dates; CRR on or after effective dates | No look-ahead found |
| Derived spreads: **verified** | SPREAD_02Y = IN02Y − US02Y, YIELD_SPREAD = IN10Y − US10Y, SPREAD_30Y = IN30Y − US30Y, RATE_SPREAD = REPO − US_FED, IN_REAL_Y = IN10Y − INIRYY (all exact) | — |

## 3. The eight profiles

The comparison is with the same engine on PE alone. "Partitions" are 32 development and 21 holdout re-cuts of the scoring blocks; "years" are 20 calendar years at 60 days.

| Profile | Holdout | vs PE alone (holdout) | Holdout partitions won | Development partitions won | Yearly t | With breaks spliced: holdout vs PE alone |
|---|---|---|---|---|---|---|
| PE alone (engine) | 0.479 | — | — | — | — | — |
| **Measured (default, 4)** | 0.457 | −0.024 | 4/21 | 32/32 * | +1.13 * | +0.000 (11/21) |
| Rates & Liquidity (8) | 0.430 | −0.056 | 1/21 | 32/32 | +0.37 | — |
| Broad (37) | 0.491 | −0.008 | 8/21 | 32/32 | +1.14 | −0.014 (2/21) |
| Valuation & Volatility (5) | 0.521 | +0.041 | 18/21 | 8/32 | −0.25 | +0.014, yearly t −0.82 |
| Legacy v2.9 (12) | 0.498 | −0.003 | 12/21 | 12/32 | −0.11 | −0.019 (2/21) |
| Classic v2.8 (14) | 0.467 | −0.026 | 5/21 | 31/32 | +0.67 | — |
| **Minimal (1)** | 0.328 | **−0.134** | 0/21 | 26/32 | −0.81 | — |
| **Breadth Only (6)** | 0.310 | **−0.155** | 0/21 | 0/32 | **−2.10** | — |
| *raw −PE (reference)* | *0.610* | *+0.114* | *21/21* | *32/32* | *+3.90* | *+0.075 (21/21), t +4.19* |

\* Measured was selected on the development years, so its development figures are biased upward. Only its holdout is a fair test.

**The recorded numbers in `config.py` are stale but were honest.**
- They reproduce on the sheet as it stood on 2026-08-18: Measured 0.5375 vs 0.5382 recorded.
- The 73 rows added since then moved Measured from 0.538 to 0.457 and −PE from 0.532 to 0.610. That swing is larger than any gap between profiles.

## 4. Overfitting evidence

- **Development vs holdout:** Measured wins 32/32 development partitions and 4/21 holdout partitions; Rates wins 32/32 and 1/21. An edge that exists only in the years the set was chosen on is overfitting.
- **Walk-forward re-selection.** Greedy selection was run using only data before each origin (2012, 2014, …, 2024), with a 250-row embargo, and the chosen set scored on the next two unseen years:
  - in-sample gains were +0.13 to +0.39;
  - out of sample the sets scored **−0.081 against PE alone (worse at 5 of 7 origins)** and −0.067 against Broad;
  - the picks were unstable: INDIAVIX alone, then CRR combinations, then CRR + USDINR.
- **The development metric is fragile.**
  - `validation.py` starts its blocks at row 0, inside the warm-up. That gives Measured a development score of 0.295; starting at the warm-up end gives 0.208.
  - Across 56 re-cuts Measured ranges from 0.21 to 0.42.
  - Greedy selection maximised a number that depends heavily on where the block boundaries fall.

## 5. Every eligible predictor, as the engine uses it

Each row is the engine with that one predictor, compared with PE alone. The bar for an edge was set before testing: at least 75% of development partitions, at least 75% of holdout partitions, and yearly t ≥ 2. **None passes.** "Sign flips" counts how often its PE-assigned direction reversed over the 78 checkpoints.

| Family | Predictor | Sign flips | Development wins | Holdout wins | Years better (60D) | Yearly t | Verdict |
|---|---|---|---|---|---|---|---|
| Valuation | NIFTY50_PB | 0 | 32/32 (+0.047) | 15/21 (+0.018) | 10/20 | +0.48 | No edge |
| Valuation | NIFTY50_DY | 0 | 6/32 (-0.045) | 13/21 (+0.014) | 7/20 | -0.84 | No edge |
| Yields & spreads | SPREAD_02Y | 4 | 26/32 (+0.048) | 0/21 (-0.134) | 11/19 | -0.81 | No edge |
| Yields & spreads | US02Y | 3 | 23/32 (+0.030) | 0/21 (-0.109) | 5/19 | -0.61 | No edge |
| Yields & spreads | SPREAD_30Y | 4 | 22/32 (+0.006) | 0/21 (-0.143) | 9/19 | -1.30 | No edge |
| Yields & spreads | IN10Y | 3 | 15/32 (+0.008) | 0/21 (-0.103) | 9/19 | -0.15 | No edge |
| Yields & spreads | IN30Y | 3 | 14/32 (-0.012) | 0/21 (-0.143) | 8/19 | -0.43 | Harmful |
| Yields & spreads | US30Y | 3 | 3/32 (-0.043) | 0/21 (-0.091) | 8/19 | -0.20 | No edge |
| Yields & spreads | US_TERM_SPREAD | 4 | 0/32 (-0.063) | 0/21 (-0.123) | 5/19 | -1.67 | Harmful |
| Yields & spreads | YIELD_SPREAD | 4 | 10/32 (-0.012) | 0/21 (-0.178) | 8/19 | -2.06 | Harmful |
| Yields & spreads | IN02Y | 3 | 3/32 (-0.043) | 2/21 (-0.057) | 9/19 | -0.88 | No edge |
| Yields & spreads | US10Y | 7 | 0/32 (-0.051) | 0/21 (-0.144) | 5/19 | -2.18 | Harmful |
| Yields & spreads | IN_TERM_SPREAD | 4 | 0/32 (-0.130) | 9/21 (-0.019) | 4/19 | -1.96 | No edge |
| Policy rates | RATE_SPREAD | 4 | 17/32 (+0.017) | 8/21 (-0.004) | 8/20 | -1.28 | No edge |
| Policy rates | CRR | 2 | 22/32 (+0.007) | 2/21 (-0.083) | 11/20 | -0.99 | No edge |
| Policy rates | REPO | 1 | 10/32 (-0.019) | 4/21 (-0.052) | 8/20 | -1.72 | No edge |
| Policy rates | US_FED | 5 | 8/32 (-0.018) | 8/21 (-0.002) | 5/20 | -1.73 | No edge |
| Inflation | IN_REAL_Y | 5 | 19/32 (-0.002) | 0/21 (-0.241) | 2/14 | -3.06 | Harmful |
| Inflation | INIRYY | 1 | 14/32 (-0.021) | 0/21 (-0.209) | 2/14 | -2.71 | Harmful |
| Market (stale) | INDIAVIX | 3 | 22/32 (+0.005) | 0/21 (-0.222) | 4/17 | -2.46 | Harmful |
| Market (stale) | USDINR | 3 | 0/32 (-0.068) | 1/21 (-0.097) | 6/20 | -1.71 | No edge |
| Breadth | 21D MA | 2 | 0/32 (-0.056) | 0/21 (-0.196) | 6/20 | -2.74 | Harmful |
| Breadth | 13D MA | 2 | 0/32 (-0.053) | 0/21 (-0.207) | 6/20 | -2.79 | Harmful |
| Breadth | 8D MA | 2 | 0/32 (-0.054) | 0/21 (-0.212) | 4/20 | -3.00 | Harmful |
| Breadth | REL_BREADTH | 2 | 0/32 (-0.056) | 0/21 (-0.208) | 4/20 | -2.76 | Harmful |
| Breadth | 5D MA | 2 | 0/32 (-0.057) | 0/21 (-0.208) | 4/20 | -2.98 | Harmful |
| Breadth | 3D MA | 2 | 0/32 (-0.057) | 0/21 (-0.209) | 4/20 | -2.96 | Harmful |
| Breadth | 2D MA | 2 | 0/32 (-0.057) | 0/21 (-0.212) | 4/20 | -2.94 | Harmful |
| Breadth | BREADTH | 2 | 0/32 (-0.059) | 0/21 (-0.218) | 4/20 | -2.98 | Harmful |
| Breadth | 2D AD_RATIO | 5 | 0/32 (-0.074) | 0/21 (-0.262) | 2/20 | -5.91 | Harmful |
| Breadth | AD_RATIO | 2 | 0/32 (-0.076) | 0/21 (-0.254) | 5/20 | -4.45 | Harmful |
| Breadth | 3D AD_RATIO | 3 | 0/32 (-0.075) | 0/21 (-0.255) | 3/20 | -5.62 | Harmful |
| Breadth | DIFF AD_RATIO | 0 | 0/32 (-0.075) | 0/21 (-0.247) | 2/20 | -6.07 | Harmful |
| Breadth | A/(A+D) | 2 | 0/32 (-0.076) | 0/21 (-0.253) | 5/20 | -4.42 | Harmful |
| Breadth | REL_AD_RATIO | 1 | 0/32 (-0.076) | 0/21 (-0.265) | 2/20 | -6.07 | Harmful |
| Breadth | 5D AD_RATIO | 5 | 0/32 (-0.080) | 0/21 (-0.262) | 2/20 | -5.62 | Harmful |
| Breadth | COUNT | 0 | 0/32 (-0.075) | 0/21 (-0.177) | 6/20 | -2.10 | Harmful |

- **NIFTY50_PB** comes closest: 32/32 development and 15/21 holdout partitions. But it wins only 10 of 20 years, and with its 2023 break spliced it falls to 8/21. Its logic is sound (book value is a steadier denominator through earnings cycles), but the measured edge comes from a data artifact.
- With 37 predictors tested, one or two near-passes are what chance alone produces.

## 6. Two checks that could have rescued the basket

- **Smaller predictor weight.** The engine gives the predictor block a fixed 50%.
  - At 25% or 10%, Broad wins 16–19 of 21 holdout partitions, with yearly t from +1.2 to +1.9.
  - But the holdout gain is **+0.002 to +0.003** in correlation: consistent, and immaterial.
  - Measured at 10% reaches t +2.6, but only on development years it was selected on.
- **Rates as theory says they should enter: the equity risk premium.**
  - EY − IN10Y is worse than EY alone: holdout −0.18 (0/21), yearly t −2.6.
  - EY − US10Y is worse still: −0.38, t −3.4.
  - On this sheet, rates subtract forward information from valuation.

## 7. Where the edge is (outside the basket)

| PE-only variant | Holdout | Yearly vs the engine's PE-only score |
|---|---|---|
| Current engine (1-year percentile → OU rescale) | 0.479 | — |
| Same percentile, OU rescale step removed | 0.514 | 19/20 years better, t +4.23 |
| 5-year percentile → OU rescale | 0.570 | 12/20, t +1.38 |
| 5-year percentile, OU rescale removed | 0.582 | 18/20, t +3.62 |
| Raw −PE | 0.610 | 17/20, t +3.90 |
| PE spliced at the 2021 break (engine as-is) | 0.534 | — |

The losses come from:
- the **OU rescale**, which reorders days within a year;
- a **1-year valuation memory**, when valuation cycles run for years;
- the **unspliced 2021 PE break**.

These are engine changes. They would move every downstream indicator (WaveTrend, Anumaan, bands, the signal log) and need their own study.

## 8. Proposal (nothing done until you confirm)

**A. The basket**
1. **New default: the PE anchor alone.** The engine changes so an empty predictor set gives the PE-only score instead of a flat zero.
   - Holdout, averaged over the 21 re-cuts: 0.494 vs Measured's 0.470 today, and 0.533 vs 0.534 with the breaks spliced. Equal or better, with no overfit selection behind it.
   - The score changes: its correlation with Measured's score is 0.85. WaveTrend, Anumaan and the signal log move with it.
2. **Remove all eight profiles:**
   - Measured: overfit.
   - Rates & Liquidity: overfit, 1/21 holdout partitions.
   - Minimal and Breadth Only: measurably worse.
   - Valuation & Volatility: two frozen columns, IN_REAL_Y harmful, and no consistent edge.
   - Classic v2.8 and Legacy v2.9: historical exhibits with no edge.
   - Broad: no edge (2/21 holdout partitions once spliced).
3. **Predictor eligibility (the Custom multiselect):**
   - Exclude the 16 breadth columns as measured harmful.
   - Add a staleness gate: a column that hasn't changed in the 30 days before the sheet's last row isn't offered. Today that catches INDIAVIX and USDINR.
4. **Drivers and Correlation pages:** show eligible columns as context, not as score inputs. Reword the Correlation page's "strong predictors" count, because correlation with PE is not an edge.
5. **Records and documentation:** replace the stale measurement records and the "chosen by measurement" comment in `config.py`, and update the landing page, GUIDE, README and CHANGELOG. Signal Validation keeps re-measuring whatever is active.

**B. Separately, if you want it next: the anchor study.** Splice the 2021 PE (and 2023 PB) breaks, lengthen the valuation memory, and re-examine the OU rescale step. This is where the measurable edge is (holdout up to about +0.10), but it is an engine change with its own validation.
