"""
Arthagati — Analogs: what followed days read like today, and whether the order held.

Every past day is sorted into the side of the Mood Score's fixed bands it was read in ON THAT DAY — Bearish
(≤ −20), Neutral, Bullish (≥ +20) — and the page reports what NIFTY did next, by band. The bands' labels
claim an order; the page tests it on every scored day, the way Validation tests the score's rank.
See precedent.py for the measurement and for the nearest-neighbour matcher this replaced, which ranked the
returns that followed it worse than ten random past dates.

What the page can and cannot say. The ORDER of the bands is tested against markets nothing predicts
(random_market.py), where a score built on PE shows some order too; the strip says whether this one is more. The
LEVEL does not hold: a band's average used as a forecast lost to the plain historical average at every horizon, and no
other level forecast tried beat it robustly, because the market's return level moves with the era. So every band figure here sits beside the all-days figure
over the same history, and the headline is the gap between them, not the band's own return.

Reading order — the house convention (see tab_mood.py):

  1 TRUST    has the order held?          Band Order                  one strip, as Mood's Score Behaviour
  2 ANCHOR   what followed this band?     Today's Band                the answer, and the chart it rests on
  3 STATE    where does today stand?      Today's Stretch             the current run, described, not tested
  4 EVENTS   which episodes made it?      Past Episodes               a dated log; a ledger closes the story
  5 DETAIL   where did the bands fall?    Band History                episode lanes, every base rate, the method

The trust layer is a strip, not a section of evidence: the reader comes for the answer, and the strip says
whether it may be read as a ranking before they reach it. When the order did not hold, a card says so there.
"""

from __future__ import annotations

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
    chance_id,
    render_chance_request,
    render_note,
    render_section_header,
    render_table_panel,
)
from ui.theme import (
    PLOTLY_MARGIN, _chart_theme, chart_color, chart_layout, chart_rgba, grid_rgba, panel_bg, style_axes,
)

#: Band → (chart colour, card tier, chip tone, bar fill). Bullish is emerald and Bearish rose, as on every page.
_BAND_STYLE = {
    "Bearish": ("rose", "tier-caution", "danger", "fill-caution"),
    "Neutral": ("slate", "tier-hold", "neutral", "fill-hold"),
    "Bullish": ("emerald", "tier-buy", "success", "fill-buy"),
}
_TONE = {"Bearish": "danger", "Neutral": "neutral", "Bullish": "success"}


def _verdict_tone(v: str) -> str:
    return {prec.VERDICT_HELD: "success", prec.VERDICT_UNPROVEN: "warning", prec.VERDICT_NOT_HELD: "danger",
            prec.VERDICT_UNTESTED: "warning", prec.VERDICT_PICKED: "warning",
            prec.VERDICT_INSUFFICIENT: "warning"}.get(v, "neutral")


@st.cache_data(max_entries=3, show_spinner=False)
def _run_precedent(mood_df: pd.DataFrame, _chance, chance_id: tuple, picked: bool) -> dict:
    # chance_id stands for _chance in the cache's key.
    return prec.build(mood_df, _chance, picked=picked).to_dict()


def _row(r: dict, split: str, band: str, h: int) -> dict:
    return next((x for x in r["rows"] if x["split"] == split and x["band"] == band and x["horizon"] == h), {})


def _ref_horizon(r: dict) -> int:
    """The horizon the copy quotes: 60 sessions where the holdout validates it, else the longest it does."""
    v = r["validated_horizons"] or r["horizons"]
    return 60 if 60 in v else max(v)


def _day(s: str) -> str:
    return fmt.when(pd.Timestamp(s)) if s else fmt.DASH


# ── 1 · TRUST ────────────────────────────────────────────────────────────────
def _order_chart(r: dict, focus: str) -> go.Figure:
    """Mean forward return by band, before the holdout (top) and on it (beneath), with the all-days level as a tick.

    The two rows share a y-axis on purpose, so the reader can see how the level and the order each differ
    between the two stretches.
    Stacked rather than side by side so a phone gets two full-width rows instead of two slivers. Today's band
    is drawn at full strength and the other two muted: they are the comparison, it is the answer.
    """
    hs = r["horizons"]
    desc = set(r["descriptive_horizons"])
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, shared_yaxes="all", vertical_spacing=0.12,
                        subplot_titles=(f"Before · to {_day(r['holdout_start'])}",
                                        f"Holdout · from {_day(r['holdout_start'])}"))
    x = [f"+{h}D" + (" *" if h in desc else "") for h in hs]
    for row, split in ((1, "Development"), (2, "Holdout")):
        for band in prec.BANDS:
            colour = _BAND_STYLE[band][0]
            cells = [_row(r, split, band, h) for h in hs]
            y = [c.get("mean") for c in cells]
            dim = [split == "Holdout" and h in desc for h in hs]
            full = 0.88 if band == focus else 0.30
            fig.add_trace(go.Bar(
                x=x, y=[np.nan if v is None else v for v in y], name=band, legendgroup=band,
                showlegend=(row == 1),
                marker=dict(color=[chart_rgba(colour, full * (0.4 if d else 1.0)) for d in dim],
                            line=dict(width=0)),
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
    fig.update_layout(**chart_layout(height=480, show_legend=True))
    fig.update_layout(barmode="group", bargap=0.42, bargroupgap=0.08, hovermode="closest")
    style_axes(fig, y_title="Mean return (%)", row=1, col=1)
    style_axes(fig, y_title="Mean return (%)", row=2, col=1)
    for a in fig.layout.annotations:          # the two row titles, in the axis face, flush left
        a.font = dict(size=12, family="JetBrains Mono, monospace", color=chart_color("slate"))
        a.x, a.xanchor = 0.0, "left"
    return fig


def _render_trust(r: dict) -> None:
    """One strip: may the answer below be read as a ranking? A card only when it may not."""
    verdict = r["verdict"]
    ref = _ref_horizon(r)
    render_section_header(
        "Band Order",
        "The labels claim an order: days read Bullish should be followed by better NIFTY returns than days read "
        "Bearish. Tested on every scored day, against the same engine on markets nothing predicts.",
        icon="shield",
        accent="emerald",
    )
    tested = ", ".join(f"+{h}D" for h in r["validated_horizons"])
    ref_s, s_h, s_d = (r["spread"][k].get(str(ref)) for k in ("All", "Holdout", "Development"))
    per_h = "; ".join(f"+{h}D {fmt.pts(r['spread']['All'].get(str(h)))}" for h in r["horizons"])
    p = r["p_value"]
    chance = r["chance_spread"].get(str(ref))
    nb, nu = (r["episode_counts"][b]["All"] for b in ("Bearish", "Bullish"))
    thin = min(nb, nu) < prec.MIN_EPISODES
    render_kpi_strip([
        {"label": "Verdict", "value": verdict,
         "subtext": (f"on {tested}, chance not measured" if verdict == prec.VERDICT_UNTESTED else f"tested on {tested}")
                    if tested else "too short to test",
         "color_class": _verdict_tone(verdict), "icon": "check-circle",
         "tooltip": f"Held: Bullish ahead of Bearish at every tested horizon, at p ≤ {val.GATE_MAX_P_VALUE:g}. A horizon is "
                    f"tested where the {r['n_scored']:,} scored days hold {val.MIN_INDEPENDENT_WINDOWS:.0f} independent windows."},
        {"label": f"+{ref}D spread", "value": fmt.pts(ref_s),
         "subtext": f"Bullish − Bearish · before the holdout {fmt.pts(s_d)}, on it {fmt.pts(s_h)}",
         "color_class": "neutral" if ref_s is None else ("success" if ref_s > 0 else "danger"),
         "icon": "bar-chart", "tooltip": f"Mean forward return, Bullish days minus Bearish days. {per_h}."
                                    + (f" Random markets average {fmt.pts(chance)} at +{ref}D." if chance is not None else "")},
        {"label": "Significance", "value": f"p {fmt.pvalue(p)}",
         "subtext": (f"one-sided · {r['n_markets']} random markets" if r["n_markets"] else
                     "not enough data" if verdict == prec.VERDICT_INSUFFICIENT else "chance not measured for this set"),
         "color_class": "neutral" if not np.isfinite(p) else ("success" if verdict == prec.VERDICT_HELD else "warning"),
         "icon": "shield",
         "tooltip": "One-sided: the labels claim Bullish ahead of Bearish, so only a spread in that direction "
                    "counts. The null is the engine run on NIFTY's own daily returns redrawn in blocks, which nothing "
                    "predicts; markets whose score never reached both sides are left out."},
        {"label": "Episodes", "value": f"{nb} · {nu}",
         "subtext": "Bearish · Bullish" + (f" · under {prec.MIN_EPISODES} is a few events" if thin else ""),
         "color_class": "warning" if thin else "neutral", "icon": "layers",
         "tooltip": f"Separate stretches of each side. On the holdout alone: "
                    f"{r['episode_counts']['Bearish']['Holdout']} Bearish, {r['episode_counts']['Bullish']['Holdout']} Bullish, "
                    "which is why the test does not rest on it."},
    ], max_cols=4, key="an-trust")

    if verdict == prec.VERDICT_INSUFFICIENT:
        render_interpretation_card(
            "Not enough precedent to test",
            f"The test needs at least {prec.MIN_BAND_DAYS} Bearish and {prec.MIN_BAND_DAYS} Bullish days with a known "
            f"outcome, and one horizon with {val.MIN_INDEPENDENT_WINDOWS:.0f} independent windows. This series does not have "
            "them, so no verdict is issued rather than a guess. Read what follows as history, not as a tested ranking.",
            color="warning")
    elif verdict == prec.VERDICT_UNPROVEN:
        render_interpretation_card(
            "The order points the right way, and chance does it too",
            f"Bullish days led Bearish ones by {fmt.pts(ref_s)} over the next {ref} sessions"
            + (f"; in markets nothing predicts the gap averages {fmt.pts(chance)}" if chance is not None else "")
            + f". {p:.1%} of those markets did as well as this one; a tested order needs {val.GATE_MAX_P_VALUE:.0%} or fewer. "
              "The bands rest on few episodes, so only a large effect could pass. Read what follows as history, not as a "
              "tested ranking.",
            color="warning")
    elif verdict == prec.VERDICT_PICKED:
        render_interpretation_card(
            "The order beats chance, on days its columns were picked from",
            "This set's columns were picked, or could have been, by how they ranked these same returns, so beating chance "
            "on them is not evidence that the order holds. Read what follows as history, not as a tested ranking.",
            color="warning")
    elif verdict == prec.VERDICT_UNTESTED:
        render_interpretation_card(
            "The order points the right way, not tested against chance",
            "Bullish days led Bearish ones. How far they lead in a market nothing predicts has not been measured for this "
            "set of columns. Read what follows as history, not as a tested ranking.",
            color="warning")
    elif verdict == prec.VERDICT_NOT_HELD:
        render_interpretation_card(
            "No demonstrable order",
            "On this predictor set Bullish days did not lead Bearish ones at every tested horizon. Read what follows as history, "
            "not as a ranking of today against the days around it. Validation measures the score itself; Drivers "
            "shows what the set is made of.",
            color="danger")


# ── 2 · ANCHOR ───────────────────────────────────────────────────────────────
def _render_anchor(r: dict) -> None:
    t = r["today"]
    band = t["band"]
    ref = _ref_horizon(r)
    held = r["verdict"] == prec.VERDICT_HELD
    render_section_header(
        "Today's Band",
        f"Today reads {band} (Mood {fmt.num(t['mood'], 1, signed=True)}). Every past day read {band}, against "
        "all past days over the same history. "
        + ("The gap is what the record above supports; the level of either moves with the era." if held else
           "The record above does not establish the gap, and the level of either moves with the era."),
        icon="target",
    )
    cards = []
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
                       + (f" Fewer than {val.MIN_INDEPENDENT_WINDOWS:.0f}: described, not tested." if thin else ""),
        })
    render_kpi_strip(cards, max_cols=4, key="an-today")

    render_chart_panel(
        _order_chart(r, band), key="an-order",
        context=f"Mean forward return by band · {band} highlighted · holdout from {_day(r['holdout_start'])}",
        chip=(r["verdict"].upper(), _verdict_tone(r["verdict"])),
        footer="Bars: mean NIFTY return over the next N sessions after the days in each band; today's band at full "
               "strength. The tick is all days over the same period. Asterisk, and dimmed in the holdout: a "
               "horizon outside the verdict.",
    )

    b_, a_ = _row(r, "All", band, ref), _row(r, "All", "All days", ref)
    d_, h_ = _row(r, "Development", band, ref), _row(r, "Holdout", band, ref)
    da, ha = _row(r, "Development", "All days", ref), _row(r, "Holdout", "All days", ref)
    gap = (b_["mean"] - a_["mean"]) if b_.get("mean") is not None and a_.get("mean") is not None else None
    where = ("ahead of the average day" if gap is not None and gap > 0.5 else
             "behind the average day" if gap is not None and gap < -0.5 else "near the average day")
    dev_b = {b: _row(r, "Development", b, ref).get("mean") for b in prec.BANDS}
    hold_b = {b: _row(r, "Holdout", b, ref).get("mean") for b in prec.BANDS}
    all_lower = all(dev_b[b] is not None and hold_b[b] is not None and hold_b[b] < dev_b[b] for b in prec.BANDS)
    body = (
        f"Across <strong>{b_.get('days', 0):,}</strong> {band} days in <strong>{b_.get('episodes') or 0}"
        f"</strong> episodes, NIFTY returned <strong>{fmt.pct(b_.get('mean'))}</strong> over the next {ref} "
        f"sessions on average, against <strong>{fmt.pct(a_.get('mean'))}</strong> for all days; "
        f"{fmt.num(b_.get('up'), 0)}% of them were up, against {fmt.num(a_.get('up'), 0)}%. The deepest fall "
        f"inside the window averaged {fmt.pct(b_.get('worst_fall'))}, against {fmt.pct(a_.get('worst_fall'))}."
        if b_.get("mean") is not None else
        f"Too few {band} days here have a closed {ref}-session window to average what followed them."
    )
    if d_.get("mean") is not None and h_.get("mean") is not None:
        body += (f"<br><br>Before the holdout {band} days returned {fmt.pct(d_['mean'])} against "
                 f"{fmt.pct(da.get('mean'))} for all days; on it, {fmt.pct(h_['mean'])} against "
                 f"{fmt.pct(ha.get('mean'))}. ")
        if held:
            body += ("<strong>The gap is what carried across; the level is the era's.</strong>"
                     + (" Every band returned less in the holdout than before it, because the whole market did: "
                        "a band's average is the past's, not a forecast of the next few months." if all_lower else ""))
        else:
            body += "The record above did not confirm the bands' order, so the gap is history, not a ranking."
    if t["episodes"] < prec.MIN_EPISODES:
        n_ep = t["episodes"]
        body += (f"<br><br>There is no completed {band} episode before this one, so there is no precedent yet."
                 if n_ep == 0 else
                 f"<br><br>Only <strong>{n_ep}</strong> completed {band} episode{'' if n_ep == 1 else 's'} before "
                 "this one: a handful of events, not a rate.")
    render_interpretation_card(f"{band} — {where}", body, color=_TONE[band] if held else "warning")


# ── 3 · STATE ────────────────────────────────────────────────────────────────
def _current_episode(r: dict) -> dict | None:
    t = r["today"]
    if not t.get("in_episode"):
        return None
    return next((e for e in reversed(r["episodes"]) if e["ongoing"] and e["band"] == t["band"]), None)


def _render_state(r: dict) -> None:
    t = r["today"]
    band = t["band"]
    cur = _current_episode(r)
    render_section_header(
        "Today's Stretch",
        f"The current run of {band} readings, as it stands. Described, not tested: how long a stretch has lasted "
        "was never shown to say when it ends.",
        icon="compass",
    )
    total = r.get("band_days", {}).get(band, 0)
    if cur is None:
        render_kpi_strip([
            {"label": f"{band} since", "value": _day(t["since"]),
             "subtext": f"{t['days']} session{'s' if t['days'] != 1 else ''}", "color_class": _TONE[band],
             "icon": "compass"},
            {"label": "Mood today", "value": fmt.num(t["mood"], 1, signed=True),
             "subtext": f"bands at ±{MOOD_BAND_INNER}", "color_class": "neutral", "icon": "activity"},
        ], max_cols=4, key="an-state")
        render_note(f"Under the {prec.MIN_EPISODE_DAYS} sessions that make an episode: so far this is a crossing "
                    "of the band edge, counted in the base rate but not as an episode.")
        return
    nc = cur["nifty_change"]
    sessions = f"{cur['days']:,} sessions in {band}" + (
        f" of {cur['span']:,}" if cur["span"] > cur["days"] else "")
    render_kpi_strip([
        {"label": f"{band} since", "value": _day(cur["start"]), "subtext": sessions,
         "color_class": _TONE[band], "icon": "compass",
         "tooltip": f"A break of under {prec.EPISODE_GAP} sessions does not end the stretch; its sessions outside "
                    f"{band} are not counted in it."},
        {"label": "Mood at entry", "value": fmt.num(cur["mood_entry"], 1, signed=True),
         "subtext": f"today {fmt.num(t['mood'], 1, signed=True)}", "color_class": "neutral", "icon": "activity"},
        {"label": "Furthest", "value": fmt.num(cur["mood_extreme"], 1, signed=True),
         "subtext": "the stretch's extreme reading", "color_class": "neutral", "icon": "activity"},
        {"label": "NIFTY across it", "value": fmt.pct(nc, 1),
         "subtext": f"{_day(cur['start'])} → today",
         "color_class": "success" if nc > 0 else "danger" if nc < 0 else "neutral", "icon": "trending-up"},
        {"label": "Weight", "value": f"{cur['weight']:.0f}%",
         "subtext": f"of all {total:,} {band} days", "color_class": "neutral", "icon": "layers",
         "tooltip": "Its share of the days behind the base rates above: what this stretch already carries in them."},
    ], max_cols=5, key="an-state")
    known = [(h, cur["fwd"][str(h)]) for h in r["horizons"] if cur["fwd"][str(h)]["known"] > 0]
    if known:
        parts = "; ".join(f"+{h}D {fmt.pct(f['mean'])} over {f['known']:,} days" for h, f in known)
        render_note(f"Its days whose window has closed were followed by: {parts}. The rest of its windows are "
                    "still open, so these are part of the record, not a verdict on the stretch.")
    else:
        render_note("None of its days has a closed window yet.")


# ── 4 · EVENTS ───────────────────────────────────────────────────────────────
def _episode_log(eps: list, horizons: list) -> pd.DataFrame:
    split = {"Development": "Before", "Holdout": "Holdout", "Across": "Across"}
    out = []
    for e in eps:
        row = {"Start": f'{pd.Timestamp(e["start"]):%Y-%m-%d}', "End": f'{pd.Timestamp(e["end"]):%Y-%m-%d}', "Sessions": e["days"], "Weight %": e["weight"],
               "Mood at entry": fmt.num(e["mood_entry"], 1, signed=True),
               "Furthest": fmt.num(e["mood_extreme"], 1, signed=True),
               "NIFTY across": fmt.pct(e["nifty_change"], 1)}
        for h in horizons:
            row[f"+{h}D"] = fmt.pct(e["fwd"][str(h)]["mean"], 1)
        row["Holdout"] = split[e["split"]]
        out.append(row)
    return pd.DataFrame(out)


def _render_events(r: dict) -> None:
    band = r["today"]["band"]
    eps = [e for e in r["episodes"] if e["band"] == band and not e["ongoing"]][::-1]
    render_section_header(
        "Past Episodes",
        f"Each completed {band} stretch, newest first; a break of under {prec.EPISODE_GAP} sessions continues a "
        f"stretch. Weight is its share of all {band} days, what it carries in the base rates; what followed is "
        "the mean over the stretch's own days.",
        icon="layers",
        accent="emerald",
    )
    if not eps:
        render_note(f"No completed {band} stretch before this one: there is no precedent to list.")
        return
    hcols = [f"+{h}D" for h in r["horizons"]]
    render_table_panel(
        _episode_log(eps, r["horizons"]), key="an-episodes", label_col="Start",
        context=f"{len(eps)} {band} episode{'s' if len(eps) != 1 else ''} · followed by, mean over its days",
        sign_color_cols={"NIFTY across", *hcols},
        col_precision={"Sessions": 0, "Weight %": 1},
        bar_cols={"Weight %": 100.0},
        max_height=560,
        footer="NIFTY across: close at the stretch's first day to its last. Followed by: NIFTY close-to-close over "
               "the next N sessions, averaged over the stretch's days, not adjusted for dividends; neighbouring "
               "stretches share part of their windows. Holdout: where the stretch fell against the holdout start.",
    )
    heavy = max(eps, key=lambda e: e["weight"])
    notes = []
    if heavy["weight"] >= 25:
        notes.append(f"One stretch carries <strong>{heavy['weight']:.0f}%</strong> of all {band} days "
                     f"({_day(heavy['start'])} → {_day(heavy['end'])}): the base rates lean on it.")
    brief = r.get("brief_days", {}).get(band, 0)
    if brief:
        notes.append(f"{brief} {band} day{'s' if brief != 1 else ''} fell in crossings shorter than "
                     f"{prec.MIN_EPISODE_DAYS} sessions: they count in the base rates, not as episodes.")
    if notes:
        render_note(" ".join(notes))


# ── 5 · DETAIL ───────────────────────────────────────────────────────────────
def _history_chart(mood_df: pd.DataFrame, r: dict) -> go.Figure:
    """NIFTY across the whole history, and beneath it each band's episodes on a lane of its own.

    Lanes, not one mixed tape. The band is told by position as well as colour; an episode is one bar, as in the
    log above, rather than a run of daily slivers; and episodes that overlap (a Neutral spell inside a bridged
    Bullish stretch) do not hide each other. Today's band is drawn at full strength and washed behind NIFTY,
    the other two are context, as in the order chart. Neutral is the middle of the scale, so it gets the grey.
    """
    focus = r["today"]["band"]
    dates = pd.to_datetime(mood_df["DATE"]).reset_index(drop=True)
    valid = (~mood_df["Is_Warmup"].to_numpy(dtype=bool)) if "Is_Warmup" in mood_df.columns else None
    b = prec.band_index(mood_df["Mood_Score"].to_numpy(dtype=float), valid)
    names = np.array(["Warm-up"] + list(prec.BANDS))[b + 1]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.70, 0.30])
    fig.add_trace(go.Scatter(
        x=dates, y=mood_df["NIFTY"], mode="lines", name="NIFTY 50", customdata=names,
        line=dict(color=chart_color("accent"), width=1.6),
        hovertemplate="%{x|%d %b %Y} · NIFTY %{y:,.0f} · read %{customdata}<extra></extra>"), row=1, col=1)

    day = pd.Timedelta(days=1)
    tick = _chart_theme()["tick"]          # secondary text ink: labels and reference lines
    for band in prec.BANDS:
        eps = [e for e in r["episodes"] if e["band"] == band]
        if not eps:
            continue
        colour = _BAND_STYLE[band][0]
        alpha = 0.90 if band == focus else 0.45
        start = [pd.Timestamp(e["start"]) for e in eps]
        end = [pd.Timestamp(e["end"]) + day for e in eps]
        fig.add_trace(go.Bar(
            orientation="h", y=[band] * len(eps), base=start,
            x=[(e1 - s1).total_seconds() * 1000.0 for s1, e1 in zip(start, end)],
            width=0.46, marker=dict(color=chart_rgba(colour, alpha), line=dict(width=0), cornerradius=3),
            hoverinfo="skip", showlegend=False), row=2, col=1)
        # The hit layer: invisible points along each bar, so a short episode is not a one-pixel target.
        hx, hy, hc = [], [], []
        for e, s1, e1 in zip(eps, start, end):
            span = pd.date_range(s1, e1 - day, periods=max(2, min(60, e["span"] // 5 + 2)))
            fwd = " · ".join(f"+{h}D {fmt.pct(e['fwd'][str(h)]['mean'])}" for h in r["horizons"][:3])
            label = (f"{band} · {_day(e['start'])} → {'today' if e['ongoing'] else _day(e['end']) + (' (could resume)' if e['open'] else '')}<br>"
                     f"{e['days']:,} sessions · {e['weight']:.1f}% of {band} days<br>followed by {fwd}")
            hx += list(span); hy += [band] * len(span); hc += [label] * len(span)
        fig.add_trace(go.Scatter(x=hx, y=hy, mode="markers", marker=dict(size=16, opacity=0), customdata=hc,
                                 hovertemplate="%{customdata}<extra></extra>", showlegend=False), row=2, col=1)
        if band == focus:
            for s1, e1 in zip(start, end):
                fig.add_vrect(x0=s1, x1=e1, row=1, col=1, fillcolor=chart_rgba(colour, 0.09), line_width=0,
                              layer="below")
        heavy = max(eps, key=lambda e: e["weight"])
        if heavy["weight"] >= 25:
            mid = pd.Timestamp(heavy["start"]) + (pd.Timestamp(heavy["end"]) - pd.Timestamp(heavy["start"])) / 2
            fig.add_annotation(x=mid, y=band, xref="x2", yref="y2", showarrow=False, text=f"{heavy['weight']:.0f}%",
                               font=dict(size=12, family="JetBrains Mono, monospace",
                                         color=_ink_on(chart_color(colour), alpha)))

    first_scored = dates[int(np.flatnonzero(b >= 0)[0])] if (b >= 0).any() else dates.iloc[-1]
    if first_scored > dates.iloc[0]:
        fig.add_vrect(x0=dates.iloc[0], x1=first_scored, row=2, col=1, fillcolor=grid_rgba(0.035), line_width=0,
                      layer="below")
    if r.get("holdout_start"):
        x0 = pd.Timestamp(r["holdout_start"])
        fig.add_shape(type="line", xref="x", yref="paper", x0=x0, x1=x0, y0=0, y1=1,
                      line=dict(color=tick, width=1.5, dash="dash"))
        fig.add_annotation(x=x0, y=1, xref="x", yref="paper", yanchor="bottom", xanchor="right", xshift=-4,
                           text=f"holdout from {_day(r['holdout_start'])}", showarrow=False,
                           font=dict(size=12, family="JetBrains Mono, monospace", color=tick))

    fig.update_layout(**chart_layout(height=480, show_legend=False, margin=dict(PLOTLY_MARGIN, t=30)))
    fig.update_layout(barmode="overlay", hovermode="x", bargap=0)
    style_axes(fig, y_title="NIFTY 50", row=1, col=1)
    # Named ticks on the log scale: Plotly's own put every thousand from 5,000 to 10,000 on it, five labels
    # stacked in an inch. One, two, three and five of each decade read the scale without crowding it.
    lo, hi = float(np.nanmin(mood_df["NIFTY"])), float(np.nanmax(mood_df["NIFTY"]))
    ticks = [m * 10 ** k for k in range(0, 8) for m in (1, 2, 3, 5) if lo * 0.9 <= m * 10 ** k <= hi * 1.1]
    fig.update_yaxes(type="log", tickformat=",.0f", tickvals=ticks or None,
                     ticktext=[f"{t:,}" for t in ticks] or None, row=1, col=1)
    style_axes(fig, row=2, col=1)
    fig.update_yaxes(type="category", categoryorder="array", categoryarray=list(prec.BANDS), showgrid=False,
                     zeroline=False, row=2, col=1)
    # A horizontal bar's length is a number of milliseconds, so Plotly would make the shared axis numeric unless told.
    fig.update_xaxes(type="date", range=[dates.iloc[0], dates.iloc[-1] + pd.Timedelta(days=20)])
    return fig


def _ink_on(fill_hex: str, alpha: float) -> str:
    """White or near-black, whichever reads on ``fill_hex`` laid at ``alpha`` over the panel."""
    ground = panel_bg().lstrip("#")
    fill = fill_hex.lstrip("#")
    rgb = [alpha * int(fill[i:i + 2], 16) + (1 - alpha) * int(ground[i:i + 2], 16) for i in (0, 2, 4)]
    lin = [(c / 255) / 12.92 if c / 255 <= 0.04045 else ((c / 255 + 0.055) / 1.055) ** 2.4 for c in rgb]
    lum = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    return "#FFFFFF" if lum < 0.19 else "#141920"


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
        "Where each band's episodes fell across the whole history, under NIFTY, and every base rate the page "
        "is built from.",
        icon="chart",
        accent="rose",
    )
    dates = pd.to_datetime(mood_df["DATE"])
    band = r["today"]["band"]
    render_chart_panel(
        _history_chart(mood_df, r), key="an-history",
        context=f"{fmt.when(dates.iloc[0])} — {fmt.when(dates.iloc[-1])} · NIFTY 50, log scale · {band} episodes "
                "shaded",
        footer=f"Lanes: each band's episodes, as in the log above; a break of under {prec.EPISODE_GAP} sessions "
               f"continues one. Stretches under {prec.MIN_EPISODE_DAYS} sessions are not drawn; their days still "
               f"count. The figure on a bar: its share of the band's days, where one episode holds a quarter or "
               f"more. Today's band at full strength and shaded behind NIFTY. Dashed: the start of the holdout. Grey "
               f"at the left: the warm-up, which the engine does not score.",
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
    validated = ", ".join(f"+{h}D" for h in r["validated_horizons"]) or "none"
    descriptive = ", ".join(f"+{h}D" for h in r["descriptive_horizons"])
    render_note(
        f"<strong>Method.</strong> The verdict is computed on every scored day, at <strong>{validated}</strong>"
        + (f"; <strong>{descriptive}</strong> is shown but not tested" if descriptive else "")
        + (f". The test is one-sided, against the engine's own bands in {r['n_markets']} markets drawn from NIFTY's "
           "daily returns, which nothing predicts" if r["n_markets"] else "")
        + f". The holdout, the last {val.HOLDOUT_FRACTION:.0%} of rows from {_day(r['holdout_start'])}, is shown beside it "
          "and not tested on its own: it holds too few episodes"
        + f". Very Bullish (≥ +{MOOD_BAND_OUTER}) and Very Bearish (≤ −{MOOD_BAND_OUTER}) days "
          "count with their side: the outer bands hold too few episodes to measure on their own. A stretch of "
          f"under {prec.MIN_EPISODE_DAYS} sessions is a crossing of the band edge, not an episode.")


def render(mood_df: pd.DataFrame, chance, on_ask, picked: bool = False) -> None:
    if mood_df is None or mood_df.empty or not {"Mood_Score", "NIFTY", "DATE"} <= set(mood_df.columns):
        render_empty_state(
            "No engine output to read",
            "The bands are read off the engine's own frame, so there is nothing to sort until a run completes.",
            eyebrow="No precedent")
        return
    r = _run_precedent(mood_df, chance, chance_id(chance), picked)
    if not r["today"]:
        render_empty_state(
            "Not enough history to sort",
            "Every row is still in the engine's warm-up, so no day has a band yet. Load a longer series in "
            "the source sheet.",
            eyebrow="No precedent")
        return
    _render_trust(r)
    if chance is None and r["verdict"] != prec.VERDICT_INSUFFICIENT:
        render_chance_request(on_ask, key="an-chance")
    _render_anchor(r)
    _render_state(r)
    _render_events(r)
    _render_detail(mood_df, r)
