"""
Arthagati — cold start: a description of the product, built from the product's
own parts.

Every block here uses the same components the analysis pages use — a section
header for each division, ``render_kpi_strip`` for the scope numbers, and the
shared panel anatomy for each engine — so the landing page sits on the same
section-rhythm contract as everything else and cannot drift into reading like
a different product's marketing page bolted to the front of this one.

Reading order:

  1 CLAIM    what is this?              The lede
  2 ANCHOR   what is it made of?        Engines
  3 DETAIL   what does it run on?       Inputs & Scope
  4 OUTCOME  what do I get?             Run Outputs

Engines follows the claim with nothing between them, because it expands the
lede's three clauses one for one. Scope is the operational particular and sits
where DETAIL sits on every other page. Outputs close, because that is what the
reader is about to press Run for.

The two grids on this page are plain divs rather than Streamlit containers,
because everything on them is static text. That is not a shortcut: a container
here is actively worse, since the wrappers Streamlit puts between a column and
its content shrink to their own content and will not grow, which is what left
the three system panels at three different heights.

The claim leads, because a reader who has not run anything needs to know what
the thing IS before they are shown what it covers.
"""

from __future__ import annotations

import html as html_mod

import streamlit as st

from config import (
    CORR_HALF_LIFE,
    CORR_REBALANCE_PERIOD,
    KALMAN_HALF_LIFE,
    ANUMAAN_COVER,
    ANUMAAN_H,
    PREDICTOR_PROFILES,
    DEFAULT_PROFILE,
    PROFILE_MEASUREMENT_CONTEXT,
    MOOD_BAND_INNER,
)
from precedent import EPISODE_GAP
from ui.components import (
    render_header,
    render_kpi_strip,
    render_notice_rail,
    render_section_header,
)

#: The three engines, as the cold-start screen describes them. Data, not
#: markup — the landing page renders them through one template, so the three
#: panels cannot drift apart in structure the way three hand-written HTML
#: blocks would.
#:
#: The order is the order of the argument: MOOD makes the claim, ANUMAAN
#: says how far it can move and how often that range has held, PRECEDENT
#: checks the claim against history without depending on the engine being
#: right.
#:
#: Rendered as ONE grid of plain divs, not three ``panel()`` containers. These
#: are static text: they gain nothing from a Streamlit container and lose
#: something real to it, since the wrappers between a column and its content
#: each shrink to their own content — so the panel with the longest copy stood
#: taller than the other two and the three spec blocks started at three
#: different heights. A CSS grid with ``grid-template-rows: auto 1fr auto``
#: makes the set uniform by construction: equal heights, and the spec rows on
#: one baseline. Same call ``_OUTCOMES`` below already makes.
_SYSTEM_PANELS = (
    ("mood", "MOOD", "The claim · valuation",
     "Scores where the market sits against its own recent history, anchored to the PE "
     "ratio and Earnings Yield, through five causal layers: decay-weighted rank "
     "correlation, an entropy penalty on noisy inputs, a decay-weighted percentile, an "
     "Ornstein-Uhlenbeck fit, and a Kalman filter. It moves AGAINST recent price by "
     "construction — cheap scores high — so a falling score during a rally is the "
     "instrument working, not failing.",
     (("Weights", f"Decay-Spearman · {CORR_HALF_LIFE}d half-life"),
      ("Normalisation", "Ornstein-Uhlenbeck"),
      ("Filter", f"Kalman · {KALMAN_HALF_LIFE}d fading memory"))),

    ("anumaan", "ANUMAAN", "The range · learned cone",
     "anumaan.pine on the Mood Score. It forecasts how far the score can move over "
     f"the next {ANUMAAN_H} sessions as an {ANUMAAN_COVER:.0f}% cone, learns the cone's "
     "width from its own misses rather than assuming it, and keeps the record of how "
     "often the score landed inside. It does not call direction: the cone is a range, "
     "and the surprise against it is measured, not predicted.",
     (("Horizon", f"{ANUMAAN_H} sessions"),
      ("Cone", f"{ANUMAAN_COVER:.0f}%, widths learned from misses"),
      ("Risk", "5 / 22 / 252-session variance blend"))),

    ("precedent", "PRECEDENT", "The record · what each band was followed by",
     "Sorts every past day into the band the score was read in on that day and reports what NIFTY did "
     "next, by band, beside all days over the same history. The labels claim an order, Bullish ahead of "
     "Bearish, and the page tests it before the holdout and on it, and against markets nothing predicts. "
     "It reports the order, not a forecast: the level of any band's return moves with the era.",
     (("Bands", f"±{MOOD_BAND_INNER}, as read on the day"),
      ("Test", "Holdout · random markets"),
      ("Episodes", f"Breaks under {EPISODE_GAP} sessions bridged"))),
)

#: What a completed run puts on the screen. Four static cards, so ONE markdown
#: block rather than four Streamlit containers — static text gains nothing from
#: a container and loses something real to it, since the anonymous row
#: Streamlit wraps markdown in does not grow to fit its content and each panel
#: clips its own last line by a different amount. A grid of plain divs has no
#: wrapper to collapse.
_OUTCOMES = (
    ("A valuation reading",
     "Where the market sits against its own recent history, in fixed bands so that "
     "\u201cbullish\u201d means the same thing on every date, with a learned cone "
     "beside it that says how far the score can move, and how often that has held."),
    ("A test of the edge",
     "Holdout Spearman rho against the same engine run on markets nothing predicts, and "
     "against the negated PE ratio, with no engine at all. The verdict turns on both, and "
     "says so when chance or PE does as well."),
    ("A measured precedent",
     "What NIFTY did after each band, beside all days over the same history, with the "
     "record of whether the bands' order held out of sample. The order is the claim; "
     "the level moves with the era, and the page says so."),
    ("The evidence",
     "Every selectable predictor's correlation, entropy and coverage, ranked by the "
     "same quality shape the engine weights with, and the columns it will not take, "
     "with the reason."),
)


def render_landing_page(version: str, sheet_configured: bool) -> None:
    ctx = PROFILE_MEASUREMENT_CONTEXT

    render_header(
        "ARTHAGATI",
        "Valuation-Anchored Sentiment · Ornstein-Uhlenbeck · Kalman · Walk-Forward Spearman",
    )

    # A missing data source is a caveat on everything below it, so it renders
    # in the app's own notice grammar, under the masthead rather than over it.
    if not sheet_configured:
        render_notice_rail([{
            "kind": "warning",
            "title": "Data source not configured",
            "body": "<code>ARTHAGATI_SHEET_ID</code> and <code>ARTHAGATI_SHEET_GID</code> "
                    "are unset, so a run will fail at ingestion. Point them at the "
                    "spreadsheet ID and worksheet GID of a sheet readable through the "
                    "Google Visualization API, then restart.",
        }])

    # ── The proposition ───────────────────────────────────────────────────
    st.markdown(
        """<div class="lede">
  <div class="lede-claim">One score prices market sentiment against its own
    history, a learned cone says how far it can move, and a held-out test says
    whether the score has ever been worth anything.</div>
  <div class="lede-cta">Press <strong>Run Analysis</strong> in the rail.</div>
</div>""",
        unsafe_allow_html=True,
    )

    # ── Coverage — the app's own KPI grammar, not a bespoke number row ─────
    # ── The three engines, as panels ──────────────────────────────────────
    render_section_header(
        "Engines",
        "Three readings of the same market, in the order the argument runs: one "
        "makes the claim, one bounds how far it can move, one checks it against "
        "history without depending on the engine being right.",
        icon="cpu",
    )
    st.markdown(
        '<div class="system-grid">'
        + "".join(
            f'<div class="system-panel">'
            f'<div class="panel-hdr"><div class="ph-left">'
            f'<span class="ph-title">{html_mod.escape(name)}</span>'
            f'<span class="ph-context">{html_mod.escape(kicker)}</span>'
            f'</div></div>'
            f'<div class="panel-copy">{html_mod.escape(body)}</div>'
            f'<div class="panel-specs">'
            + "".join(
                f'<div class="lookback-row">'
                f'<span class="lbl">{html_mod.escape(k)}</span>'
                f'<span class="val">{html_mod.escape(v)}</span></div>'
                for k, v in specs
            )
            + "</div></div>"
            for _cls, name, kicker, body, specs in _SYSTEM_PANELS
        )
        + "</div>",
        unsafe_allow_html=True,
    )

    render_section_header(
        "Inputs & Scope",
        f"Measured on the reference sheet {ctx['measured_date']}: {ctx['rows']:,} rows "
        f"spanning {ctx['span']}, holdout {ctx['holdout']}, validated on "
        f"{ctx['validated_on']} against {ctx['markets']:,} random markets.",
        icon="database",
    )
    render_kpi_strip(
        [
            {"label": "Predictor Profiles", "value": str(len(PREDICTOR_PROFILES)),
             "subtext": "Each carrying the out-of-sample correlation it actually "
                        "achieved on the reference sheet, alongside the no-engine "
                        "baseline it has to beat"},
            {"label": "Default Profile", "value": PREDICTOR_PROFILES[DEFAULT_PROFILE]["label"],
             "subtext": "PE and Earnings Yield, no predictors. The other profiles add macro, "
                        "breadth and valuation series. Columns computed from NIFTY's price "
                        "are withheld"},
            {"label": "Daily History Per Run", "value": "~20y",
             "subtext": f"Walk-forward throughout: statistics for a segment are "
                        f"estimated on data through the previous checkpoint, "
                        f"rebalanced every {CORR_REBALANCE_PERIOD} days"},
        ],
        max_cols=3,
        key="landing-inputs",
    )

    # ── Run outputs ────────────────────────────────────────────────
    render_section_header(
        "Run Outputs",
        "Four things land on screen when a run finishes, and each one is stated "
        "with the reason it can be trusted or the reason it cannot.",
        icon="target",
    )
    st.markdown(
        '<div class="outcome-grid">'
        + "".join(
            f'<div class="outcome"><div class="o-t">{html_mod.escape(t)}</div>'
            f'<div class="o-d">{html_mod.escape(d)}</div></div>'
            for t, d in _OUTCOMES
        )
        + "</div>",
        unsafe_allow_html=True,
    )
