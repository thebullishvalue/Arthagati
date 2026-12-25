# Research: basket audit, anchor study, analogs study and PE study

> **Read this first.** The first three studies judge a score by its rho inside short blocks, and by p-values against
> shifted copies of itself. The fourth found that a score built on PE does well on that measure even in a market
> nothing predicts. The first three reports are kept as written. Treat their "edge", "held out of sample" and
> "beats" claims as unproven, and their p-values as too small.

Four studies of the Mood Score against forward NIFTY 50 returns. The first three ran on the
reference sheet at 5,058 rows (2006-06-08 → 2026-12-03), the fourth at 5,073 (to 2026-12-24). This branch,
`research/v2.14.0`, also holds the engine that the second study led to; that
engine is not on `main`. v2.15.0 on `main` rebuilt the Analogs page on the third
study, and v2.17.0 replaced the test on the fourth.

| Report | Question | Answer, in one line |
|---|---|---|
| [BASKET_AUDIT.md](BASKET_AUDIT.md) | Which predictors, and which profiles, have a measured edge? | None beats the PE anchor alone. Measured wins 32/32 development re-cuts but 4/21 holdout re-cuts. |
| [ANCHOR_STUDY.md](ANCHOR_STUDY.md) | Can the anchor itself be read better? ("Study B") | Yes: 5-year memory, a fixed probit scale instead of the OU rescale, and a splice across the 2021-03-31 PE break. |
| [ANALOGS_STUDY.md](ANALOGS_STUDY.md) | Do the Analogs page's matches say what happens next, and what can a valuation regime claim instead? | No: the matches ranked what followed below the average of random past dates at every horizon, and below all 20 random draws at +20D. As a level no regime forecast beat the historical average robustly; the bands' order held out of sample (Bullish − Bearish +8.4 pts at +60D on the holdout, p 0.005). v2.15.0 is built on that. |
| [PE_STUDY.md](PE_STUDY.md) | Should a PE-only profile be the default, and with what memory and rescaling? | Not shown. Longer memory without the rescale ranks better, but random markets gain about two thirds as much. The test itself was at fault: Measured goes from p 0.005 to 0.121, and Analogs to 0.069. |

v2.14.0 (commit `41d5a89`) is Study B implemented with the profiles kept. With
B, every profile improves on the app's own single holdout cut (Measured
0.456 → 0.640, −PE baseline 0.624). Averaged over 21 re-cuts of the holdout,
every profile is still below the anchor alone (0.611 on the single cut). See
`anchor/records.json` and the v2.14.0 entry in `CHANGELOG.md`.

## Data

The sheet is **not** in this repository, and neither are the `.pkl` caches
built from it (see `.gitignore`). Export the sheet as CSV and point the scripts
at it:

```bash
export ARTHAGATI_LOCAL_CSV=/path/to/sheet.csv
```

## Which engine each script needs

The scripts load the app's own functions, so the engine version matters.
`ARTHAGATI_REPO` says which checkout to load; it defaults to this one (v2.14.0).

| Engine | Scripts |
|---|---|
| **v2.13.4** (`31edd6e`) | every script in `basket/`, and in `anchor/`: `grid`, `wf`, `display`, `bandret`, `bands2`, `downstream`, `preds_new` |
| **v2.14.0** (this branch) | `anchor/verify_impl.py`, `anchor/measure_profiles.py`, `anchor/robust_B.py` |
| **v2.13.14** (`a4858ba`) | every script in `analogs/` except `a15_verdicts.py` |
| **v2.15.0** to v2.16.0 | `analogs/a15_verdicts.py` |
| **v2.16.0** (`2e63f06`) | every script in `pe/` except `v217.py` |
| **v2.17.0** (`416d62b`) or later (`main`) | `pe/v217.py` |

To get a v2.13.4 checkout next to this one:

```bash
git worktree add ../arthagati-v2.13.4 31edd6e
export ARTHAGATI_REPO=$(cd ../arthagati-v2.13.4 && pwd)   # unset it for the v2.14.0 scripts
```

## Run order

Run each script from its own folder (`cd research/basket`, `cd research/anchor`, `cd research/analogs`, `cd research/pe`):
they read their inputs with relative paths.

**1. Caches, on v2.13.4**

- `basket/build.py`: loads the sheet through the app's loader. It writes
  `pre.pkl`, the per-predictor percentiles, checkpoint correlations and entropies.
  It then checks the fast engine replica in `common.py` against the app for
  Measured and Broad; expect a max |diff| of about 1e-13.
- `basket/splice.py`: the same, with PE spliced at 2021-03-31 (×0.8298) and
  PB at 2023-09-29 (×0.7678). It writes `pre_splice.pkl`.

**2. Basket audit (BASKET_AUDIT.md), on v2.13.4**

| Script | What it measures |
|---|---|
| `integrity.py` | Per-column coverage, changes, longest flat run and last change. This found the stale INDIAVIX and USDINR and the sparse CRR. |
| `single.py` | The anchor alone, then the anchor plus each predictor by itself. |
| `profiles.py` | Each preset profile, against the anchor alone, with yearly paired blocks. |
| `fragility.py` | The development score under validation.py's partition and under 40 alternative block partitions. |
| `consistency.py` | Each predictor, and the ERP (EY − IN10Y), across 32 dev and 21 holdout re-cuts and 20 yearly blocks. It produces the table in `pred_table.md`. |
| `nested.py` | Walk-forward re-selection: greedy selection on past data only, scored on the next two unseen years. |
| `anchor.py` | The anchor's memory (half-life 252 days → expanding) with and without the OU step, raw −PE and EY, and the PE break around April 2021. |
| `lastchecks.py` | One-day valuation jumps the index does not explain, and the predictor weight set to 25% and 10%. |
| `compare.py` | The sheet as it is against the spliced sheet: the anchor alone, raw −PE, PB, four profiles, and Broad with its predictors weighted at 25% and 10%. |

**3. Anchor study (ANCHOR_STUDY.md), on v2.13.4**

| Script | What it measures | Needs |
|---|---|---|
| `grid.py` | Memory (half-life 126 days → never forget) × scaling (OU or fixed) × splice. | `pre.pkl` |
| `wf.py` | Walk-forward choice of those settings on past data only, scored on the next two unseen years. | `grid_sig.pkl` from `grid.py` |
| `display.py` | Band shares, range and today's value for the candidate scores. | `pre.pkl` |
| `bandret.py` | Forward 60- and 250-day returns by band at the v2.13 bands (±20/45). | `display.pkl` |
| `bands2.py` | Band shares and forward returns at ±20/45, ±30/60, ±20/60 and ±30/70; a splice check; and the scores at 13 named peaks and lows. | `display.pkl` |
| `downstream.py` | Score deciles, WaveTrend crossovers and Anumaan calibration on each candidate score. The output is in `downstream.out`. | `display.pkl` |
| `preds_new.py` | Each predictor again, on top of the new anchor. | `pre_splice.pkl` |

**4. The v2.14.0 implementation, on this branch (unset `ARTHAGATI_REPO`)**

| Script | What it checks |
|---|---|
| `verify_impl.py` | The app's v2.14.0 engine against the research version, and that the splice leaves rows before 2021-03-31 unchanged. Measured matches exactly. Broad differs by about 0.33 because `pre_splice.pkl` also splices PB, which the app does not. |
| `measure_profiles.py` | Every profile under validation.py's own cut, before and after B. It writes `records.json`, the numbers recorded in `config.py`. Needs `pre.pkl` built on v2.13.4. |
| `robust_B.py` | Every profile against the anchor alone over 21 holdout re-cuts and 20 calendar years. |

**5. Analogs study (ANALOGS_STUDY.md), on v2.13.14**

The order and each script's inputs are in the report's Scripts section. In short: `a01_engine.py`, `pe.py` and
`a12_profiles.py` build the caches; `a02`–`a07` test the old matcher; `a08`–`a14` test regimes and the band order;
`a15_verdicts.py` runs the app's own verdict per profile and needs a v2.15.0 to v2.16.0 checkout.

**6. PE study (PE_STUDY.md), on v2.16.0, then v2.17.0**

Always set `ARTHAGATI_REPO` for these: they have no default. Each `.out` file is the script's output.

| Script | What it measures | Needs |
|---|---|---|
| `s1.py` | Memory × rescaling × splice for a PE-only score, the rescale taken apart, and a walk-forward choice. | |
| `s2.py` | The v2.16.0 verdicts, band shares, Anumaan and a yearly bootstrap for each reading. | |
| `s3.py` | Band order by threshold, against shifted labels. | `V.pkl` from `s2.py` |
| `s4.py` | Memory against Precedent, and the first random markets. | `V.pkl` |
| `s5.py 400`, then `s5r.py` | Every reading on 400 random markets, and its table (`s5.out`). | |
| `s6.py` | Differences between readings against random markets, and other block lengths. | `s5.pkl` |
| `v217.py` | The v2.17.0 app's verdicts per profile (`v217.out`), and `v217.py blocks` for block length (`v217_blocks.out`). | v2.17.0 |

## Method, in brief

- **Scoring:** the same as `validation.py`. The holdout is the last 25%
  (2021-10-26 onward, 1,264 rows), and each score is the mean Spearman ρ over
  6 blocks and the horizons. Studies validated at 20 and 60 sessions; the
  v2.14.0 records use the app's 20, 60 and 125.
- **Robustness:** a result counts only if it holds in at least 75% of the dev
  re-cuts, in at least 75% of the holdout re-cuts, and year by year with t ≥ 2.
  This rule was fixed before the results were seen.
- **Selection:** settings are chosen on past data only (walk-forward) and
  judged on data the choice never saw.
- **PE study:** the null is 400 markets redrawn from NIFTY's own daily returns, with the engine run on each.
- **Analogs study:** every forecast is rebuilt on each day from data known that
  day and scored against the plain historical average known that day. The band
  order is tested against 200 circular shifts of the band labels, which keep how
  long bands last.
