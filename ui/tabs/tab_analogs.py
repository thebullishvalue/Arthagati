"""
Arthagati — Analogs: what followed days read like today, and whether the order held.

Every past day is sorted into the side of the Mood Score's fixed bands it was read in ON THAT DAY — Bearish
(≤ −20), Neutral, Bullish (≥ +20) — and the page reports what NIFTY did next, by band. The bands' labels
claim an order; the page tests it before the holdout and on it, the way Validation tests the score's rank.
See precedent.py for the measurement and for the nearest-neighbour matcher this replaced, which ranked the
returns that followed it worse than ten random past dates.

What the page can and cannot say. The ORDER of the bands held out of sample on the reference sheet. The
LEVEL did not: in every form tried, a band's average used as a forecast lost to the plain historical average,
because the market's return level moves with the era. So every band figure here sits beside the all-days figure
over the same history, and the headline is the gap between them, not the band's own return.

Reading order:

  1 TRUST    has the order held?          Band Order, Out of Sample
  2 ANCHOR   what followed this band?     Today's Band
  3 EVENTS   which episodes made it?      Past Episodes
  4 DETAIL   where did the bands fall?    Band History
"""

from __future__ import annotations

import html as html_mod

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import precedent as prec
import validation as val
from config import MOOD_BAND_INNER, MOOD_BAND_OUTER
from ui import format as fmt
from ui.components import (
    render_chart_panel,
    render_empty_state,
    render_interpretation_card,
    render_kpi_strip,
    render_note,
    render_section_header,
    render_table_panel,
)
from ui.theme import chart_color, chart_layout, chart_rgba, grid_rgba, style_axes

#: Episode cards rendered, newest first. Every episode counts in the base rate.
MAX_EPISODE_CARDS = 12

#: Band → (chart colour, card tier, chip tone, bar fill). Bullish is emerald and Bearish rose, as on every page.
_BAND_STYLE = {
    "Bearish": ("rose", "tier-caution", "danger", "fill-caution"),
    "Neutral": ("slate", "tier-hold", "neutral", "fill-hold"),
    "Bullish": ("emerald", "tier-buy", "success", "fill-buy"),
}
_TONE = {"Bearish": "danger", "Neutral": "neutral", "Bullish": "success"}


def _verdict_tone(v: str) -> str:
    return {prec.VERDICT_HELD: "success", prec.VERDICT_NOT_HELD: "danger",
            prec.VERDICT_INSUFFICIENT: "warning"}.get(v, "neutral")


@st.cache_data(max_entries=3, show_spinner=False)
def _run_precedent(mood_df: pd.DataFrame) -> dict:
    return prec.build(mood_df).to_dict()


def _row(r: dict, split: str, band: str, h: int) -> dict:
    return next((x for x in r["rows"] if x["split"] == split and x["band"] == band and x["horizon"] == h), {})


def _ref_horizon(r: dict) -> int:
    """The horizon the copy quotes: 60 sessions where the holdout validates it, else the longest it does."""
    v = r["validated_horizons"] or r["horizons"]
    return 60 if 60 in v else max(v)


def _day(s: str) -> str:
    return fmt.when(pd.Timestamp(s)) if s else fmt.DASH


# ── 1 · TRUST ────────────────────────────────────────────────────────────────
def _order_chart(r: dict) -> go.Figure:
    """Mean forward return by band, before the holdout (top) and on it (beneath), with the all-days level as a tick.

    The two rows share a y-axis on purpose: the reader should SEE that the holdout's bars sit lower than the
    development bars in every band, and that their order did not change. That is the page's whole claim.
    Stacked rather than side by side so a phone gets two full-width rows instead of two slivers.
    """
    hs = r["horizons"]
    desc = set(r["descriptive_horizons"])
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, shared_yaxes="all", vertical_spacing=0.12,
                        subplot_titles=(f"Before the holdout · to {_day(r['holdout_start'])}",
                                        f"Holdout · from {_day(r['holdout_start'])}"))
    x = [f"+{h}D" + (" *" if h in desc else "") for h in hs]
    for row, split in ((1, "Development"), (2, "Holdout")):
        for band in prec.BANDS:
            colour = _BAND_STYLE[band][0]
            cells = [_row(r, split, band, h) for h in hs]
            y = [c.get("mean") for c in cells]
            dim = [split == "Holdout" and h in desc for h in hs]
            fig.add_trace(go.Bar(
                x=x, y=[np.nan if v is None else v for v in y], name=band, legendgroup=band,
                showlegend=(row == 1),
                marker=dict(color=[chart_rgba(colour, 0.32 if d else 0.88) for d in dim], line=dict(width=0)),
                customdata=[[band, c.get("days", 0), c.get("windows", 0), c.get("episodes") or 0] for c in cells],
                hovertemplate="%{customdata[0]} · %{x}: %{y:+.1f}%<br>%{customdata[1]:,} days · "
                              "%{customdata[2]} windows · %{customdata[3]} episodes<extra></extra>",
            ), row=row, col=1)
        alld = [_row(r, split, "All days", h).get("mean") for h in hs]
        fig.add_trace(go.Scatter(
            x=x, y=[np.nan if v is None else v for v in alld], mode="markers", name="All days",
            legendgroup="all", showlegend=(row == 1),
            marker=dict(symbol="line-ew", size=30, line=dict(width=2, color=chart_color("accent"))),
            hovertemplate="All days · %{x}: %{y:+.1f}%<extra></extra>",
        ), row=row, col=1)
        fig.add_hline(y=0, line_color=grid_rgba(0.11), line_width=1, row=row, col=1)
    fig.update_layout(**chart_layout(height=520, show_legend=True))
    fig.update_layout(barmode="group", bargap=0.42, bargroupgap=0.08, hovermode="closest")
    style_axes(fig, y_title="Mean return (%)", row=1, col=1)
    style_axes(fig, y_title="Mean return (%)", row=2, col=1)
    for a in fig.layout.annotations:          # the two row titles, in the axis face, flush left
        a.font = dict(size=10, family="JetBrains Mono, monospace", color=chart_color("slate"))
        a.x, a.xanchor = 0.0, "left"
    return fig


def _render_trust(r: dict) -> None:
    verdict = r["verdict"]
    ref = _ref_horizon(r)
    render_section_header(
        "Band Order, Out of Sample",
        "Every past day sorted into the band the engine read that day. The labels claim an order: Bullish days "
        "should be followed by better NIFTY returns than Bearish ones. Tested before the holdout and on it, "
        "against the same bands shifted in time.",
        icon="shield",
        accent="emerald",
    )
    cards = [{"label": "Verdict", "value": verdict, "subtext": "on validated horizons",
              "color_class": _verdict_tone(verdict), "icon": "check-circle"}]
    for h in r["validated_horizons"]:
        s_h, s_d = r["spread"]["Holdout"].get(str(h)), r["spread"]["Development"].get(str(h))
        cards.append({
            "label": f"+{h}D spread · holdout", "value": fmt.pts(s_h),
            "subtext": f"Bullish − Bearish · before {fmt.pts(s_d)}",
            "color_class": "neutral" if s_h is None else ("success" if s_h > 0 else "danger"),
            "icon": "bar-chart",
        })
    p = r["p_value"]
    cards.append({"label": "Significance", "value": f"p {fmt.pvalue(p)}",
                  "subtext": f"one-sided · {r['n_permutations']} shifted band series",
                  "color_class": "neutral" if not np.isfinite(p) else
                  ("success" if p <= val.GATE_MAX_P_VALUE else "danger"),
                  "icon": "shield"})
    render_kpi_strip(cards, max_cols=6, key="an-trust")

    render_chart_panel(
        _order_chart(r), key="an-order",
        context=f"Mean forward return by band · holdout from {_day(r['holdout_start'])}",
        chip=(verdict.upper(), _verdict_tone(verdict)),
        footer="Bars: mean NIFTY return over the next N sessions after the days in each band. The tick is all "
               "days over the same period. Asterisk, and dimmed in the holdout: a horizon the holdout holds too "
               "few independent windows to test.",
    )

    dev_b = {b: _row(r, "Development", b, ref).get("mean") for b in prec.BANDS}
    hold_b = {b: _row(r, "Holdout", b, ref).get("mean") for b in prec.BANDS}
    all_lower = all(dev_b[b] is not None and hold_b[b] is not None and hold_b[b] < dev_b[b] for b in prec.BANDS)
    if verdict == prec.VERDICT_HELD:
        title = "The order held — the level did not" if all_lower else "The order held"
        body = (
            f"Days read <strong>Bullish</strong> were followed by better NIFTY returns than days read "
            f"<strong>Bearish</strong>, before the holdout and on it: "
            f"<strong>{fmt.pts(r['spread']['Development'].get(str(ref)))}</strong> and "
            f"<strong>{fmt.pts(r['spread']['Holdout'].get(str(ref)))}</strong> over +{ref}D, at "
            f"<strong>p {fmt.pvalue(r['p_value'])}</strong> against {r['n_permutations']} shifted copies of "
            "the same bands. That order is the claim this page can support."
            "<br><br><strong>What it is not.</strong> A band's average is the past's, not a forecast of the next "
            "few months. "
            + (f"Every band returned less in the holdout than before it — Bullish "
               f"{fmt.pct(dev_b['Bullish'])} before, {fmt.pct(hold_b['Bullish'])} on it, at +{ref}D — because "
               "the whole market did. " if all_lower else "")
            + "Read each band against the all-days tick beside it, which moved with it."
        )
    elif verdict == prec.VERDICT_INSUFFICIENT:
        title = "Not enough precedent to test"
        body = (
            f"The holdout needs at least {prec.MIN_BAND_DAYS} Bearish and {prec.MIN_BAND_DAYS} Bullish days "
            "with a known outcome at every horizon it can support, and at least one horizon with "
            f"{val.MIN_INDEPENDENT_WINDOWS:.0f} independent windows. This series does not have them, so no "
            "verdict is issued rather than a guess. The base rates below are history, not a tested ranking."
        )
    else:
        title = "No demonstrable order"
        body = (
            "On this predictor set the bands' order either reverses, before the holdout or on it, or is not "
            f"distinguishable from shifted copies of the same bands (p {fmt.pvalue(r['p_value'])}). Read the "
            "base rates below as history, not as a ranking of today against the days around it. Validation "
            "measures the score itself; Drivers shows what the set is made of."
        )
    render_interpretation_card(title, body, color=_verdict_tone(verdict))

    validated = ", ".join(f"+{h}D" for h in r["validated_horizons"]) or "none"
    descriptive = ", ".join(f"+{h}D" for h in r["descriptive_horizons"])
    thin = [b for b in ("Bearish", "Bullish") if r["episode_counts"][b]["Holdout"] < prec.MIN_EPISODES]
    render_note(
        f"The verdict is computed on <strong>{validated}</strong>, the horizons a "
        f"{r['n_holdout']:,}-row holdout can support."
        + (f" <strong>{descriptive}</strong> is shown but not tested." if descriptive else "")
        + " One-sided: the labels claim Bullish ahead of Bearish, so only a spread in that direction counts."
        + (" In the holdout " + " and ".join(
              f"the {b} side holds <strong>{r['episode_counts'][b]['Holdout']}</strong> "
              f"episode{'s' if r['episode_counts'][b]['Holdout'] != 1 else ''}" for b in thin)
           + ": the shifted-band test allows for how long bands last, but a side this short is a few events."
           if thin else "")
        + f" Very Bullish (≥ +{MOOD_BAND_OUTER}) and Very Bearish (≤ −{MOOD_BAND_OUTER}) days count with their "
          "side: the outer bands hold too few episodes to measure on their own.")


# ── 2 · ANCHOR ───────────────────────────────────────────────────────────────
def _render_anchor(r: dict) -> None:
    t = r["today"]
    band = t["band"]
    render_section_header(
        "Today's Band",
        f"Every past day read {band}, against all past days over the same history. The record above is why "
        "the gap between them can be read; the level of either moves with the era.",
        icon="target",
    )
    cards = [{"label": "Band today", "value": band,
              "subtext": f"Mood {fmt.num(t['mood'], 1, signed=True)} · since {_day(t['since'])} · "
                         f"{t['days']:,} sessions",
              "color_class": _TONE[band], "icon": "compass",
              "tooltip": f"Bands are fixed: Bullish at +{MOOD_BAND_INNER} and above, Bearish at "
                         f"−{MOOD_BAND_INNER} and below. A break of under {prec.EPISODE_GAP} sessions does not "
                         "end the stretch."}]
    for h in r["horizons"]:
        b_, a_ = _row(r, "All", band, h), _row(r, "All", "All days", h)
        bm, am = b_.get("mean"), a_.get("mean")
        gap = (bm - am) if bm is not None and am is not None else None
        thin = b_.get("windows", 0) < val.MIN_INDEPENDENT_WINDOWS
        cards.append({
            "label": f"+{h}D · vs all days" + (" *" if thin else ""),
            "value": fmt.pts(gap),
            "subtext": f"{fmt.pct(bm)} vs {fmt.pct(am)} · {fmt.num(b_.get('up'), 0)}% up",
            "color_class": "neutral" if gap is None else ("success" if gap > 0 else "danger"),
            "icon": "trending-up" if (gap or 0) >= 0 else "trending-down",
            "tooltip": f"{b_.get('days', 0):,} {band} days in {b_.get('episodes') or 0} episodes, "
                       f"{b_.get('windows', 0)} non-overlapping {h}-session windows."
                       + (" Fewer than 10: described, not tested." if thin else ""),
        })
    render_kpi_strip(cards, max_cols=5, key="an-today")

    ref = _ref_horizon(r)
    b_, a_ = _row(r, "All", band, ref), _row(r, "All", "All days", ref)
    d_, h_ = _row(r, "Development", band, ref), _row(r, "Holdout", band, ref)
    da, ha = _row(r, "Development", "All days", ref), _row(r, "Holdout", "All days", ref)
    gap = (b_["mean"] - a_["mean"]) if b_.get("mean") is not None and a_.get("mean") is not None else None
    where = ("ahead of the average day" if gap is not None and gap > 0.5 else
             "behind the average day" if gap is not None and gap < -0.5 else "near the average day")
    held = r["verdict"] == prec.VERDICT_HELD
    body = (
        f"Across <strong>{b_.get('days', 0):,}</strong> {band} days in <strong>{b_.get('episodes') or 0}"
        f"</strong> episodes, NIFTY returned <strong>{fmt.pct(b_.get('mean'))}</strong> over the next {ref} sessions on "
        f"average, against <strong>{fmt.pct(a_.get('mean'))}</strong> for all days; "
        f"{fmt.num(b_.get('up'), 0)}% of them were up, against {fmt.num(a_.get('up'), 0)}%. The deepest fall "
        f"inside the window averaged {fmt.pct(b_.get('worst_fall'))}, against {fmt.pct(a_.get('worst_fall'))}."
    )
    if d_.get("mean") is not None and h_.get("mean") is not None:
        body += (f"<br><br>Before the holdout {band} days returned {fmt.pct(d_['mean'])} against "
                 f"{fmt.pct(da.get('mean'))} for all days; on it, {fmt.pct(h_['mean'])} against "
                 f"{fmt.pct(ha.get('mean'))}. ")
        body += ("The gap is what carried across; the level is the era's." if held else
                 "The record above did not confirm the bands' order, so the gap is history, not a ranking.")
    if t["episodes"] < prec.MIN_EPISODES:
        body += (f"<br><br>Only <strong>{t['episodes']}</strong> completed {band} episodes before this one: a "
                 "handful of events, not a rate.")
    render_interpretation_card(f"{band} — {where}", body,
                               color=_TONE[band] if held else "warning")


# ── 3 · EVENTS ───────────────────────────────────────────────────────────────
def _fwd_tile(h: int, val_: float | None) -> str:
    if val_ is None:
        return (f'<div class="analog-fwd-tile neutral"><span class="analog-fwd-label">+{h}D</span>'
                f'<span class="analog-fwd-value">{fmt.DASH}</span></div>')
    cls = "pos" if val_ > 0 else "neg" if val_ < 0 else "flat"
    return (f'<div class="analog-fwd-tile {cls}"><span class="analog-fwd-label">+{h}D</span>'
            f'<span class="analog-fwd-value">{fmt.pct(val_, 1)}</span></div>')


def _episode_card_html(ep: dict, horizons: list) -> str:
    """One episode, as markup, so the set composes into ONE grid (see the note in theme.css).

    NOTE on layout: the f-string below has NO blank lines and starts at column 0. Both are load-bearing —
    Streamlit feeds the string to a CommonMark parser, a blank line inside an HTML block CLOSES it, and the
    opening tag needs at most three spaces of indent to be recognised as an HTML block at all.
    """
    _, tier, tone, fill = _BAND_STYLE[ep["band"]]
    tiles = "".join(_fwd_tile(h, ep["fwd"][str(h)]["mean"]) for h in horizons)
    grid_style = f"grid-template-columns:repeat({max(1, len(horizons))},1fr);"
    eyebrow = "Episode · ongoing" if ep["ongoing"] else {
        "Holdout": "Episode · holdout", "Development": "Episode · before holdout",
        "Across": "Episode · across the holdout start"}[ep["split"]]
    span = f"{_day(ep['start'])} → {'today' if ep['ongoing'] else _day(ep['end'])}"
    me, mx, nc = ep["mood_entry"], ep["mood_extreme"], ep["nifty_change"]
    w = float(ep["weight"])
    return f"""\
<div class="analog-card {tier}">
  <div class="analog-card-head">
    <div class="analog-card-id">
      <div class="analog-eyebrow">{eyebrow}</div>
      <div class="analog-symbol">{html_mod.escape(span)}</div>
    </div>
    <span class="chip chip-{tone}">{ep['days']:,} sessions</span>
  </div>
  <div class="analog-stat-row">
    <div class="analog-stat">
      <span class="analog-stat-label">Mood at entry</span>
      <span class="analog-stat-value">{fmt.num(me, 1, signed=True)}</span>
    </div>
    <div class="analog-stat">
      <span class="analog-stat-label">Furthest</span>
      <span class="analog-stat-value">{fmt.num(mx, 1, signed=True)}</span>
    </div>
    <div class="analog-stat">
      <span class="analog-stat-label">NIFTY across it</span>
      <span class="analog-stat-value {fmt.tone_of(nc)}">{fmt.pct(nc, 1)}</span>
    </div>
  </div>
  <div class="analog-fwd-block">
    <div class="analog-fwd-block-label">Followed by · mean over its days</div>
    <div class="analog-fwd-grid" style="{grid_style}">{tiles}</div>
  </div>
  <div class="analog-card-foot">
    <span class="analog-foot-label">Weight</span>
    <div class="conviction-bar"><div class="conviction-bar-fill {fill}" style="width:{min(100.0, w):.0f}%;"></div></div>
    <span class="analog-foot-pct">{"<1" if 0 < w < 0.5 else f"{w:.0f}"}%</span>
  </div>
</div>
"""


def _render_events(r: dict) -> None:
    band = r["today"]["band"]
    eps = [e for e in r["episodes"] if e["band"] == band][::-1]
    render_section_header(
        "Past Episodes",
        f"Each stretch the engine stayed {band}, newest first; a break of under {prec.EPISODE_GAP} sessions "
        f"counts as the same stretch. What followed is the mean over the stretch's own days. Weight is its "
        f"share of all {band} days: what it carries in the base rate above.",
        icon="layers",
        accent="emerald",
    )
    shown = eps[:MAX_EPISODE_CARDS]
    st.markdown('<div class="analog-grid">' + "".join(_episode_card_html(e, r["horizons"]) for e in shown)
                + "</div>", unsafe_allow_html=True)
    heavy = max(eps, key=lambda e: e["weight"]) if eps else None
    t = r["today"]
    note = (f"{len(eps)} {band} episode{'s' if len(eps) != 1 else ''} in all"
            + (f"; the newest {len(shown)} shown" if len(eps) > len(shown) else "") + ".")
    if not t.get("in_episode", True):
        note += (f" Today's stretch is {t['days']} session{'s' if t['days'] != 1 else ''} old, under the "
                 f"{prec.MIN_EPISODE_DAYS} that make an episode: so far it is a crossing of the band edge.")
    brief = r.get("brief_days", {}).get(band, 0)
    if brief:
        note += (f" {brief} {band} day{'s' if brief != 1 else ''} fell in crossings shorter than "
                 f"{prec.MIN_EPISODE_DAYS} sessions: they count in the base rate, not as episodes.")
    if heavy is not None and heavy["weight"] >= 25:
        note += (f" One stretch carries <strong>{heavy['weight']:.0f}%</strong> of all {band} days "
                 f"({_day(heavy['start'])} → {_day(heavy['end'])}): the base rate leans on it.")
    note += (" Neighbouring stretches share part of their forward windows. NIFTY returns are close-to-close and "
             "not adjusted for dividends.")
    render_note(note)


# ── 4 · DETAIL ───────────────────────────────────────────────────────────────
def _history_chart(mood_df: pd.DataFrame, r: dict) -> go.Figure:
    """NIFTY across the whole history, with the band the engine read each day as a tape beneath it."""
    dates = pd.to_datetime(mood_df["DATE"]).reset_index(drop=True)
    valid = (~mood_df["Is_Warmup"].to_numpy(dtype=bool)) if "Is_Warmup" in mood_df.columns else None
    b = prec.band_index(mood_df["Mood_Score"].to_numpy(dtype=float), valid)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=[0.84, 0.16])
    fig.add_trace(go.Scattergl(x=dates, y=mood_df["NIFTY"], mode="lines", name="NIFTY 50",
                               line=dict(color=chart_color("accent"), width=1.3),
                               hovertemplate="NIFTY %{y:,.0f}<extra></extra>"), row=1, col=1)
    t = dates.astype("int64").to_numpy() / 1e6
    w = np.r_[np.diff(t), np.median(np.diff(t))] if len(t) > 1 else np.full(len(t), 864e5)
    names = np.array(["Warm-up"] + list(prec.BANDS))[b + 1]
    colours = [chart_rgba("slate", 0.10) if k < 0 else chart_rgba(_BAND_STYLE[prec.BANDS[k]][0], 0.85) for k in b]
    fig.add_trace(go.Bar(x=dates, y=np.ones(len(dates)), width=w, offset=0.0, name="Band",
                         marker=dict(color=colours, line=dict(width=0)), showlegend=False,
                         customdata=names, hovertemplate="%{customdata}<extra></extra>"), row=2, col=1)
    if r.get("holdout_start"):
        x0 = pd.Timestamp(r["holdout_start"])
        fig.add_shape(type="line", xref="x", yref="paper", x0=x0, x1=x0, y0=0, y1=1,
                      line=dict(color=grid_rgba(0.35), width=1, dash="dash"))
    fig.update_layout(**chart_layout(height=420, show_legend=False))
    fig.update_layout(barmode="overlay", bargap=0, hovermode="x unified")
    style_axes(fig, y_title="NIFTY 50", row=1, col=1)
    fig.update_yaxes(type="log", tickformat=",.0f", row=1, col=1)
    style_axes(fig, row=2, col=1)
    fig.update_yaxes(visible=False, range=[0, 1], row=2, col=1)
    return fig


def _detail_table(r: dict) -> pd.DataFrame:
    out = []
    for band in list(prec.BANDS) + ["All days"]:
        for h in r["horizons"]:
            a, d, ho = _row(r, "All", band, h), _row(r, "Development", band, h), _row(r, "Holdout", band, h)
            out.append({
                "Band": band, "Horizon": f"+{h}D", "Days": a.get("days"), "Episodes": a.get("episodes"),
                "Windows": a.get("windows"), "Mean": a.get("mean"), "Median": a.get("median"),
                "Up %": a.get("up"), "Worst fall": a.get("worst_fall"), "Fall ≥10%": a.get("fall_share"),
                "Before holdout": d.get("mean"), "Holdout": ho.get("mean"),
            })
    return pd.DataFrame(out)


def _render_detail(mood_df: pd.DataFrame, r: dict) -> None:
    render_section_header(
        "Band History",
        "NIFTY across the whole history with the band the engine read on each day beneath it, and every "
        "base rate the page is built from. The dashed line is the start of the holdout.",
        icon="chart",
        accent="rose",
    )
    dates = pd.to_datetime(mood_df["DATE"])
    render_chart_panel(
        _history_chart(mood_df, r), key="an-history",
        context=f"{fmt.when(dates.iloc[0])} — {fmt.when(dates.iloc[-1])} · log scale",
        footer="Tape: rose Bearish, grey Neutral, emerald Bullish, faint the warm-up rows the engine does not "
               "score.",
    )
    render_table_panel(
        _detail_table(r), key="an-base-rates", label_col="Band",
        context="All history; the last two columns split it at the holdout",
        sign_color_cols={"Mean", "Median", "Worst fall", "Before holdout", "Holdout"},
        col_precision={"Days": 0, "Episodes": 0, "Windows": 0, "Mean": 1, "Median": 1, "Up %": 0,
                       "Worst fall": 1, "Fall ≥10%": 0, "Before holdout": 1, "Holdout": 1},
        max_height=520,
        footer=f"Mean and median: NIFTY close-to-close over the next N sessions, in percent, not adjusted for "
               f"dividends. Worst fall: the deepest close inside the window below the day's close, averaged; "
               f"Fall ≥10%: the share of days that saw one at least {prec.FALL_PCT:.0f}% deep. Windows: "
               "non-overlapping forward windows among the band's days, the count to hold a rate to.",
    )


def render(mood_df: pd.DataFrame) -> None:
    if mood_df is None or mood_df.empty or not {"Mood_Score", "NIFTY", "DATE"} <= set(mood_df.columns):
        render_empty_state(
            "No engine output to read",
            "The bands are read off the engine's own frame, so there is nothing to sort until a run completes.",
            eyebrow="No precedent")
        return
    r = _run_precedent(mood_df)
    if not r["today"]:
        render_empty_state(
            "Not enough history to sort",
            "Every row is still in the engine's warm-up, so no day has a band yet. Load a longer series in "
            "the source sheet.",
            eyebrow="No precedent")
        return
    _render_trust(r)
    _render_anchor(r)
    _render_events(r)
    _render_detail(mood_df, r)
