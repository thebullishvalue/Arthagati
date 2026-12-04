# Arthagati: the PE anchor (Study B)

**Data:** your sheet only, 5,058 rows from 2006-06-08 to 2026-12-03.
**Scoring:** the same as `validation.py`. The holdout is 2021-10-26 onward, validated at 20 and 60 sessions. Results are averaged over 32 development and 21 holdout re-cuts of the scoring blocks, then checked year by year across 20 years.
**The comparison:** the engine's PE-only score (holdout 0.494 averaged over the re-cuts) and raw −PE (0.608).
**No code changed.**

## Verdict

Three fixes to how the engine reads PE recover almost all of PE's edge. The holdout rises from 0.494 to 0.596.

1. **Splice the 2021-03-31 PE break.** It biases every reading since 2021 toward bullish.
2. **Lengthen the valuation memory** from a 1-year half-life to about 5 years.
3. **Drop the OU rescaling step.** Map the percentile straight to the ±100 scale.

The choice holds out of sample. At **every** walk-forward origin from 2010 to 2024, past data alone picks long memory and no OU step. That choice beats today's engine on the next two unseen years at **8 of 8 origins** (+0.064 on average). The predictor selection changed its picks at every origin and lost at 5 of 7.

**Proposal A is confirmed.** With the anchor fixed, every profile and every predictor lowers the holdout. The best case, Measured at 10% weight, adds +0.004.

## 1. The 2021-03-31 break

- Implied earnings (NIFTY ÷ PE) jump **20.5%** in one day; NIFTY moved −1%. This is NSE's switch to consolidated earnings. The next-largest jump in 20 years is 8.5%, and those smaller ones line up with results seasons and index rebalances. It is the only methodology break.
- **Splice:** multiply PE before 2021-03-31 by 0.830, the factor the sheet itself shows on that day. EY follows as 100/PE.
- **It is causal-safe.** Scaling all earlier history by one constant leaves every score before the break *identical* (verified). It only changes how post-break days compare with pre-break history.
- **Effect:** a rank test barely sees it, because it is a level shift. But the level is what you read:
  - since late 2021 the unspliced score averages +10.8 points, against −6.2 spliced;
  - it is why the app read **+35.5 (Bullish) at the October 2021 top**.

## 2. Valuation memory

| Half-life of the PE percentile | Development | Holdout | Years better than today's engine |
|---|---|---|---|
| 6 months | 0.245 | 0.493 | 14/20 |
| **1 year (today's setting)** | 0.293 | 0.549 | 18/20 |
| 2 years | 0.320 | 0.584 | 18/20 |
| 4 years | 0.333 | 0.594 | 18/20 |
| **5 years** | 0.336 | 0.596 | 18/20 (t +3.5) |
| 10 years | 0.342 | 0.599 | 18/20 |
| Never forgets | 0.348 | 0.601 | 18/20 (t +3.7) |

*(All rows spliced, no OU step. The OU step itself is in section 3.)*

- The gain rises to about 4–5 years, then flattens.
- **Logic:** valuation mean reversion runs over multi-year cycles. A 1-year memory turns the score into "PE against the past year", which is closer to an oscillator than a valuation reading.
- **I recommend 5 years over "never forgets"** despite a 0.005 cost. Twenty years holds only about four valuation cycles, and a finite memory can adapt if Indian equities re-rate for good. Never-forgetting can't.

## 3. The OU rescaling step

- **What it does:** it re-scales the score each day using estimates it re-computes as it goes (an expanding mean and spread, and an OU mean a/(1−b) with b ≈ 0.98). Within a year these drift, which adds a slow time trend.
- **Cost:** it lowers the year-by-year correlation with forward 60-day returns in **19 of 20 years** and helps in only one (2021, by +0.004). It costs as much as −0.19 in single years (2007, 2010, 2014 and 2022 all lose −0.14 or more).
- **Why it can't help:** a percentile's centre and spread are already known (0.5, uniform), so re-estimating them only adds noise.
- **Proposed replacement:** a fixed mapping, `score = −30 × probit(PE percentile)`, clipped to ±100. That reads as "how many standard deviations today's PE sits from its history, × 30", on the same scale MOOD_SCALE = 30 aims for today. Any fixed mapping gives identical correlations, so the choice only affects display.
- The OU fit stays as a *diagnostic*, estimated on the final score: the half-life reading and the 90-day projection.

## 4. What changes for the user

**Character is unchanged:** the same daily movement (median 1.55 vs 1.44 points), about 16–17 band changes a year, and the same persistence (20-day autocorrelation 0.86).

**Ordering is cleaner.** Mean forward 250-day NIFTY return by decile of the score, from most bearish to most bullish:

| | D1 | D2 | D3 | D4 | D5 | D6 | D7 | D8 | D9 | D10 | Steps up |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Today's app | −4.1 | +0.2 | +4.6 | +11.8 | +11.3 | +11.1 | +18.8 | +20.7 | +20.2 | +19.7 | 5/9 |
| New score | +6.0 | +2.6 | +4.7 | +4.7 | +5.7 | +10.4 | +10.5 | +16.0 | +17.7 | +35.6 | **8/9** |

Today's app separates mainly its bottom three deciles (helped by the single 2008 episode). The new score orders the whole range.

**Episodes:**

| Date | PE | Today's app | New | NIFTY 250 days later |
|---|---|---|---|---|
| 2008-01-08 pre-GFC peak | 28.3 | −49.9 | −92.7 | −55% |
| 2009-03-09 GFC low | 12.2 | +23.8 | +53.5 | +102% |
| 2015-03-03 peak | 24.1 | −46.4 | −51.2 | −17% |
| 2020-01-17 pre-COVID | 28.6 | +4.9 | −53.1 | +17% |
| 2020-03-23 COVID low | 17.1 | +81.1 | +49.0 | +95% |
| **2021-10-18 peak** | 28.2 | **+35.5** | **−37.0** | −5% |
| 2022-06-17 low | 18.9 | +45.4 | +10.1 | +23% |
| **2024-09-26 peak** | 24.4 | **−2.7** | **−33.5** | −6% |
| 2025-03-03 low | 19.7 | +25.8 | +16.1 | +11% |
| **Today** | 20.9 | **+29.8 Bullish** | **+7.8 Neutral** | — |

**Bands need new thresholds.**
- The new score is lopsided: NIFTY spent long stretches expensive relative to its history. Under today's ±20/±45 bands, "Very Bearish" would fire on 17.6% of days.
- On every threshold set tested, the expensive side means *below-average* returns (+4–7% over 250 days vs +11% neutral), but it doesn't grade further. Expensive markets can stay expensive; Jan 2020 is the example.
- The cheap side grades strongly (+26% to +65%).

| Thresholds | V.Bear | Bear | Neutral | Bull | V.Bull | 250D forward return by band |
|---|---|---|---|---|---|---|
| Today's app, 20/45 | 0.7% | 21.2% | 46.5% | 24.4% | 7.1% | −39 / −0 / +11 / +20 / +23 |
| New, 20/45 | 17.6% | 26.0% | 42.9% | 11.2% | 2.3% | +5 / +4 / +12 / +26 / +61 |
| **New, 30/60 (z 1 and 2)** | 9.9% | 22.8% | 60.5% | 5.9% | 0.9% | +6 / +4 / +11 / +38 / +64 |
| New, 30/70 | 6.9% | 25.8% | 60.5% | 6.3% | 0.5% | +7 / +4 / +11 / +39 / +65 |

I recommend **30/60**: one and two standard deviations from the valuation history, so the bands keep a fixed meaning.

**Downstream:**
- **WaveTrend's crossovers become informative.** After a bullish cross the next 60 days return +3.2%, against +1.4% after a bearish cross. On today's score the gap is +2.7% vs +2.3%.
- **Anumaan stays calibrated:** the cone holds 80.0% against its 80% target, and the touch levels 19.5% / 19.8% against 20%.
- **Every downstream reading changes** with the score: the signal log, Similar Periods, Validation and the regime diagnostics.

## 5. Proposal (with A), awaiting your go-ahead

1. **The score is the PE anchor alone** (Proposal A). Remove the predictor profiles. Predictors stay visible as context on Drivers and Correlation.
2. **Splice known methodology breaks in the engine's PE.** The list is `2021-03-31`, with the factor taken from the sheet on that day. The PE shown elsewhere stays as the sheet has it, and the splice is stated in the docs.
3. **Valuation memory:** `PCT_HALF_LIFE` 252 → 1260 (5 years).
4. **Replace the OU rescale** with `score = −30 · probit(percentile)`, clipped to ±100. Keep the OU fit as the half-life diagnostic and the projection, estimated on the final score.
5. **Bands:** 30/60.
6. **Records and documentation:** new validation records; a GUIDE section on the anchor; README, landing, CHANGELOG, and the `config.py` notes.

**Caveats:**
- The holdout has now been examined many times. The cleanest evidence is the walk-forward test (8/8), which never uses future data to choose.
- Twenty years is about four valuation cycles.
- NIFTY returns here are price-only, without dividends.
