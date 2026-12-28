<div align="center">

# ARTHAGATI

**अर्थगति**

Valuation-Anchored Sentiment · Ornstein-Uhlenbeck · Kalman · Walk-Forward Spearman

[![Version](https://img.shields.io/badge/version-2.25.2-2B5FD9)](CHANGELOG.md) [![Python](https://img.shields.io/badge/python-3.10%2B-3776AB)](requirements.txt) [![Streamlit](https://img.shields.io/badge/streamlit-1.52.2-FF4B4B)](requirements.txt) [![License](https://img.shields.io/badge/license-proprietary-6B7280)](LICENSE) [![Pragyam Family](https://img.shields.io/badge/pragyam-family-0F1217)](#the-pragyam-family)

</div>

> One score prices market sentiment against its own history, a second instrument says how far
> it can move, and a test against chance says whether NIFTY's returns have followed it.

## Overview

Arthagati answers one question: **what is the market's sentiment state, how far should that
reading be trusted, and have returns followed it?** It reads macro, breadth and valuation
series from a Google Sheet and scores the market against its own history, anchored to the PE
ratio and Earnings Yield. A learned cone says how far the score can move, and a test on every scored day,
against markets nothing predicts and against the plain PE ratio, says whether returns have followed the score more than
chance would have it. On the reference sheet that is not established, and the app says so.

## What It Does

It ingests macro, breadth, and valuation data from a Google Sheet and
produces five outputs:

| Output | Range | Description |
|--------|-------|-------------|
| **Mood Score** | −100 to +100 | PE and Earnings Yield against their own history. The default profile, PE Only, stops there; the others blend in correlation-weighted predictors |
| **WaveTrend** | (unbounded) | LazyBear oscillator on Mood Score with WT1/WT2 crossover signals |
| **Anumaan** | σ | [`anumaan.pine`](https://github.com/thebullishvalue/Indicator) on the Mood Score: a learned 80% cone with touch levels, the surprise against it, trend and risk tapes, and its own calibration record. Drawn under the mood chart |
| **Precedent** | — | What NIFTY did after the days read in each band, against all days over the same history, and whether the band order beats chance. Shown on the Analogs page |
| **Predictor Assessment** | — | Transparency into which variables follow the valuation anchor, and how closely |

## Quick Start

### Local

```bash
# 1. Set environment variables with your Sheet coordinates
export ARTHAGATI_SHEET_ID="<your-spreadsheet-id>"
export ARTHAGATI_SHEET_GID="<your-worksheet-gid>"

# 2. Make sure the sheet is "Anyone with the link can view"

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run
streamlit run arthagati.py
```

To run the tests: `pip install pytest`, then `python -m pytest`. They use a synthetic sheet and need
no network or credentials.

### Streamlit Cloud

1. Push repo to GitHub
2. **App Settings → Environment Variables** — add `ARTHAGATI_SHEET_ID` and `ARTHAGATI_SHEET_GID`
3. Deploy

## Project Structure

```
arthagati.py        Streamlit app: ingestion, the engine pipeline, the pages
config.py           every tunable constant, the predictor profiles and their measurements
validation.py       the signal validation (every scored day, random markets, the PE ratio to beat)
random_market.py    the null both tests share: markets nothing predicts, drawn from NIFTY's own returns
chance.py           those markets' results for each profile, measured ahead and shipped (chance.npz)
precedent.py        what followed each mood band, and whether the band order beats chance
core/               the family console (logger_config.py) and Anumaan's engine (anumaan.py)
ui/                 theme.css + theme.py (the family design system), components,
                    signals, the Anumaan pane, format
ui/tabs/            one module per page and panel: landing, mood, analogs, drivers,
                    validation, configuration, and the panels they share
static/fonts/       the two typefaces, served by the app
tools/              measure_chance.py, which rewrites chance.npz, and measure_power.py, what the test can find
tests/              causality, determinism, loading, the verdict, the tape (pytest)
docs/               the guide and the product vision
```

## Documentation

| Document | What it covers |
|---|---|
| [Guide](docs/GUIDE.md) | The system architecture, its mathematics, the data schema, configuration and predictor profiles, features |
| [Vision](docs/VISION.md) | The curation philosophy: which theories were adopted, which were cut, and why |
| [Changelog](CHANGELOG.md) | Every release since v1.2.0, newest first |

## The Pragyam Family

Twelve Streamlit applications built on one design system and one set of components, so a
panel, a table, a chart or a number reads the same in each.

| Product | What it is |
|---|---|
| [**Tattva**](https://github.com/thebullishvalue/Tattva) | Cross-asset fair value, with a call only where its own record supports one |
| [**Nishkarsh**](https://github.com/thebullishvalue/Nishkarsh) | Nifty 50 inference: a top-down forecast and bottom-up breadth, read as one |
| **Arthagati** · *this repository* | Valuation-anchored market sentiment, tested against chance |
| [**Vyapti**](https://github.com/thebullishvalue/Vyapti) | Market breadth: where participation stands, which way it moves, and what that has meant |
| [**Aarambh**](https://github.com/thebullishvalue/Aarambh) | Fair value for the NIFTY 50 PE, how unusual the gap is, and what that has been worth |
| [**Pragyam**](https://github.com/thebullishvalue/Pragyam) | Portfolio curation that spreads risk rather than predicting returns |
| [**Sanket**](https://github.com/thebullishvalue/Sanket) | A momentum book to run, and two tested signals to read |
| [**Vaaydo**](https://github.com/thebullishvalue/Vaaydo) | An F&O trade screener on option positioning, with futures tickets |
| [**Anumaan**](https://github.com/thebullishvalue/Indicator) | A chart terminal: calibrated risk, stops and exposure, audited on the chart it is on |
| [**Nivesa**](https://github.com/thebullishvalue/Nivesa) | A bond portfolio ledger: cost, yield, duration and cashflows across accounts |
| [**Samhita**](https://github.com/thebullishvalue/Samhita) | A portfolio tracker: live prices, performance and risk against the benchmark |
| [**Swing**](https://github.com/thebullishvalue/Swing) | A portfolio tracker for the swing book, on the same engine as Samhita |

## License

Proprietary. © 2026 @thebullishvalue. All rights reserved. The source is visible here
for reference only: viewing it grants no right to use, copy, modify or distribute it.
See [LICENSE](LICENSE).

## Disclaimer

Arthagati is a research and decision-support tool, not investment advice. Nothing it shows is
a recommendation to buy or sell any security, and past or measured results do not guarantee
future ones. Every decision made with it is your own.

---

<div align="center"><sub>© 2026 @thebullishvalue · Part of the Pragyam product family</sub></div>
