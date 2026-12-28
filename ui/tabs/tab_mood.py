"""
Arthagati — Mood Engine: the reading, and how the score got there.

This is the app's front door: the instrument, and everything read off it.

Reading order — the house convention every page follows:

  1 TRUST   how does the score behave?         Score Behaviour
  2 ANCHOR  the instrument itself              Mood Score & Studies
            how far it can go, and was that    Anumaan Reading
            true here?
  3 STATE   what the window contains           Window Statistics
  4 EVENTS  where the oscillator turned        Crossover Log

The log closes the page: it is a dated ledger rather than a summary, and a
ledger belongs at the end.

The three-pane stack:

  Row 1 · Mood Score   the score, the Kalman filter's band, its reversion path, with
                       NIFTY on a second axis. Anumaan draws nothing here: it
                       has its own pane, and its levels are read in the strip below
  Row 2 · Anumaan      anumaan.pine on the Mood Score: the surprise against the
                       learned landing band, with the trend, ladder, risk and
                       risk-momentum tapes (ui/anumaan_pane.py)
  Row 3 · WaveTrend    LazyBear oscillator on the Mood Score itself, crossovers

Anumaan sits directly under the score because it is ABOUT the score: its
columns are the score's own move, measured against what it was forecast to
move. WaveTrend is an oscillator built from the score, and follows it.

MSF Spread was removed in v2.13.0. Tested against NIFTY 50 forward returns on
the 2021-2026 holdout, the composite scored -0.04 to +0.02 (p 0.31 to 0.56) at
5 to 125 days, and none of its four components survived a multiple-testing
correction, alone or beyond the Mood Score.

The index rides on the mood pane's secondary axis rather than on a chart of its
own. The two belong together: the score is anchored to PE, so it moves AGAINST
price by construction (rho about -0.54 against the trailing 60-day return), and
a reader who sees them apart reads a falling score during a rally as the engine
being wrong. On one pane the relationship is the first thing visible.

Mood Score, Anumaan and WaveTrend y-axes are REVERSED — bearish above the axis.
That is the convention the signal panes share, so a reader tracking a single
vertical does not have to flip their reading between rows: a score that fell
draws its Anumaan column upward, under the line that rose on screen. The NIFTY
axis is NOT reversed: it is a price, and an inverted price axis is a trap.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from config import (
    ANUMAAN_COVER, ANUMAAN_H, ANUMAAN_TOUCH, REVERSION_LAG, WT_OB_LEVEL_1, WT_OB_LEVEL_2,
)
from ui import anumaan_pane as anp
from ui import format as fmt
from ui import signals as sig
from ui.components import (
    render_chart_panel,
    render_kpi_strip,
    render_empty_state,
    render_section_header,
    render_table_panel,
)
from ui.market_days import next_sessions
from ui.theme import (
    chart_color, chart_layout, chart_rgba, grid_rgba, style_axes,
    style_secondary_axis,
)

_TRI = 9  # marker size of the crossover glyphs

#: The stack, by pane count: row heights, figure height, gap between rows.
#: The mood pane keeps about the same height whichever panes sit under it.
_STACK = {
    1: ([1.0], 440, 0.0),
    2: ([0.65, 0.35], 560, 0.06),
    3: ([0.48, 0.28, 0.24], 790, 0.055),
}
#: ui.signals speaks in semantic tones; the card system speaks in CSS
#: modifier names. One table translates, so neither has to know the other.
_TONE = {"pos": "success", "neg": "danger", "warn": "warning",
         "info": "info", "neutral": "neutral"}


def _proj_sessions(n_window: int, longest: int) -> int:
    """How far to draw the reversion path: about a seventh of the plot, never past ``longest``.

    A fixed length gave a one-month window three months of projection.
    """
    return int(np.clip(n_window // 6, 5, longest))


#: Sessions in "lately" on the behaviour strip: about five years.
_RECENT = 1250


def _state_cards(mood_df: pd.DataFrame) -> list[dict]:
    """How the score has behaved: how long a reading lasts, where it returns to, and where it has lived.

    A Regime label stood here until v2.25.0, with the Hurst exponent and the entropy it was made of. On 90 sessions
    neither could be told from chance: their spread was that of a shuffled score, and neither said anything about its
    own value 90 sessions later.
    """
    last = mood_df.iloc[-1]
    scored = mood_df.loc[~mood_df["Is_Warmup"].astype(bool), "Mood_Score"] if "Is_Warmup" in mood_df.columns else mood_df["Mood_Score"]
    recent = scored.tail(_RECENT)
    long_enough = len(scored) >= 2 * _RECENT
    return [
        {"label": "Half-life", "value": fmt.num(last.get("Half_Life"), 0),
         "subtext": "Sessions for the score to lose half its distance",
         "color_class": "neutral", "icon": "cpu",
         "tooltip": f"Its distance from the level it returns to. Measured by how much of that is left {REVERSION_LAG} sessions later."},
        {"label": "Returns to", "value": fmt.num(last.get("Centre"), 1, signed=True),
         "subtext": "The level it drifts back towards",
         "color_class": "neutral", "icon": "target",
         "tooltip": "Worked out from the score's whole history with the half-life. The dotted path on the chart runs to it."},
        {"label": "Filtered score", "value": fmt.num(last.get("Smoothed_Mood_Score"), 1, signed=True),
         "subtext": f"With day-to-day noise taken out; the score is {fmt.num(last['Mood_Score'], 1, signed=True)}",
         "color_class": "neutral", "icon": "activity",
         "tooltip": "A Kalman filter's estimate of the score. The shaded band on the chart is how sure the filter is of it."},
        {"label": "Average, 5 years" if long_enough else "Average",
         "value": fmt.num((recent if long_enough else scored).mean(), 1, signed=True),
         "subtext": (f"{fmt.num(scored.mean(), 1, signed=True)} over the whole history" if long_enough else
                     "over the scored history"),
         "color_class": "neutral", "icon": "bar-chart",
         "tooltip": "The score compares valuation with its own past, so years of cheaper or dearer readings than before move the "
                    "middle of the recent ones away from zero. Read a band beside this figure."},
    ]


def _with_turns(mood_df: pd.DataFrame) -> pd.DataFrame:
    """The frame with WaveTrend's crossovers marked: +1 rose from below zero, −1 fell from above it.

    Found on the whole history and cut to the window with everything else. Found inside the window, its first 32 rows
    counted as warm-up, and the 6M view showed 6 of its 10.
    """
    turn = np.zeros(len(mood_df), dtype=int)
    if {"WT1", "WT2"} <= set(mood_df.columns):
        down, up = sig.wt_crossovers(mood_df["WT1"].to_numpy(dtype=float), mood_df["WT2"].to_numpy(dtype=float))
        turn[down], turn[up] = -1, 1
    return mood_df.assign(WT_Turn=turn)


def _signal_log(df: pd.DataFrame, limit: int = 14) -> pd.DataFrame:
    """WaveTrend crossovers as a dated list, newest first.

    The pane marks these as triangles the reader has to hunt for across an 800px
    stack. The log is the same events with the state at the time, off the same column.
    """
    events = df[df["WT_Turn"] != 0].iloc[::-1].head(limit)
    return pd.DataFrame([{
        "Date": e["DATE"].date(),
        "Crossover": "WT1 rose above WT2" if e["WT_Turn"] > 0 else "WT1 fell below WT2",
        "Where": "Below zero" if e["WT_Turn"] > 0 else "Above zero",
        "Mood": float(e["Mood_Score"]),
        "NIFTY": float(e["NIFTY"]),
    } for _, e in events.iterrows()])


def _window_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Window statistics as a table, not four metric cards.

    Four cards for four related statistics of one series is a KPI strip that
    should have been a table: the reader wants to compare high against low
    against mean, and cards put a border through every comparison.
    """
    dates = df["DATE"].to_numpy()
    rows = []
    for label, arr in (("Mood Score", df["Mood_Score"].to_numpy(dtype=float)),):
        finite = np.isfinite(arr)
        if not finite.any() or len(arr) != len(dates):
            continue
        vals = np.where(finite, arr, np.nan)
        hi, lo = int(np.nanargmax(vals)), int(np.nanargmin(vals))
        rows.append({
            "Series": label,
            "Last": float(arr[int(np.max(np.flatnonzero(finite)))]),
            "High": float(vals[hi]), "High on": pd.Timestamp(dates[hi]).date(),
            "Low": float(vals[lo]), "Low on": pd.Timestamp(dates[lo]).date(),
            "Average": float(np.nanmean(vals)), "Standard deviation": float(np.nanstd(vals)),
        })
    return pd.DataFrame(rows)


def render(mood_df, *, timeframes, ou_proj_sessions) -> None:
    mood_df = _with_turns(mood_df)
    tf = st.session_state.get("tf_selected", "1Y")
    mask = sig.window(mood_df, timeframes, tf)
    df = mood_df.loc[mask].copy()

    # A very short window — a fresh sheet, or a window over a holiday break —
    # still needs enough points to draw.
    if len(df) < 2:
        df = mood_df.tail(min(len(mood_df), 30)).copy()

    # ── 1 · TRUST ─────────────────────────────────────────────────────────
    render_section_header(
        "Score Behaviour",
        "How long a reading lasts, where it drifts back to, and where it has been lately. "
        "Descriptive: none of this says which way the market goes.",
        icon="cpu",
        accent="violet",
    )
    render_kpi_strip(_state_cards(mood_df), max_cols=4, key="mood-state")

    # ── 2 · ANCHOR ────────────────────────────────────────────────────────
    render_section_header(
        "Mood Score & Studies",
        "The score and its filter's band, with NIFTY behind. Under it, Anumaan: how far the score moved "
        "against how far it was forecast to, with strips for trend and risk. Last, WaveTrend, an oscillator "
        "made from the score. All three are drawn upside down: Bearish is at the top.",
        icon="activity",
    )

    if df.empty:
        render_empty_state("Nothing to draw", "The sheet has no scored day.", eyebrow="Empty window")
        return

    show_wt = "WT1" in df.columns and "WT2" in df.columns
    show_an = anp.available(df)
    accent, brass = chart_color("accent"), chart_color("amber")

    # The panes, in order. Anumaan directly under the score it reads, then the
    # oscillator. Row 1 carries a secondary axis for the index; the others do not.
    panes = ["mood"] + (["anumaan"] if show_an else []) + (["wt"] if show_wt else [])
    rows = {name: i + 1 for i, name in enumerate(panes)}
    heights, height, spacing = _STACK[len(panes)]
    fig = make_subplots(rows=len(panes), cols=1, shared_xaxes=True,
                        vertical_spacing=spacing, row_heights=heights,
                        specs=[[{"secondary_y": True}]] + [[{}]] * (len(panes) - 1))

    # ── Row 1 · Mood Score ────────────────────────────────────────────────
    if "Confidence_Upper" in df.columns and "Confidence_Lower" in df.columns:
        fig.add_trace(go.Scatter(x=df["DATE"], y=df["Confidence_Upper"], mode="lines",
                                 line=dict(width=0), showlegend=False, hoverinfo="skip"),
                      row=1, col=1, secondary_y=False)
        fig.add_trace(go.Scatter(x=df["DATE"], y=df["Confidence_Lower"], mode="lines",
                                 line=dict(width=0), hoverinfo="skip",
                                 fill="tonexty", fillcolor=chart_rgba("accent", 0.12),
                                 name="Filter band"),
                      row=1, col=1, secondary_y=False)

    # NIFTY first, so the mood line and its band draw OVER the price rather
    # than under it — the score is the subject of this pane, the index is the
    # reference it is read against.
    # Dimmer and thinner than any signal on the figure, and deliberately the
    # same slate at lower alpha rather than a colour of its own: NIFTY is the
    # REFERENCE this pane is read against, not a fifth series competing with
    # the four that carry claims. At full weight it read as one.
    fig.add_trace(go.Scattergl(x=df["DATE"], y=df["NIFTY"], mode="lines",
                               name="NIFTY 50 (right)",
                               hovertemplate="NIFTY 50: %{y:,.0f}<extra></extra>",
                               line=dict(color=chart_rgba("slate", 0.55), width=1.0)),
                  row=1, col=1, secondary_y=True)
    fig.add_trace(go.Scattergl(x=df["DATE"], y=df["Mood_Score"], mode="lines",
                               name="Mood Score", line=dict(color=accent, width=1.6)),
                  row=1, col=1, secondary_y=False)

    last = df.iloc[-1]

    # ── Reversion path ────────────────────────────────────────────────────
    # Where the score goes if it closes on its usual level at its usual pace (reversion_fit in
    # arthagati.py). A description, not a call: 60 sessions out it has been about a tenth closer
    # than "no change" at best. Not drawn until the fit has a year of pairs.
    n_proj = _proj_sessions(len(df), ou_proj_sessions)
    proj_dates = pd.to_datetime(next_sessions(last["DATE"], n_proj))
    half_life, centre = float(last.get("Half_Life", np.nan)), float(last.get("Centre", np.nan))
    proj_mood = centre + (float(last["Mood_Score"]) - centre) * 0.5 ** (np.arange(1, n_proj + 1) / half_life)
    drawn = bool(np.isfinite(proj_mood).all())
    if drawn:
        fig.add_trace(go.Scatter(x=proj_dates, y=proj_mood, mode="lines",
                                 name="Reversion path",
                                 line=dict(color=accent, width=1.2, dash="dot"), opacity=0.6),
                      row=1, col=1, secondary_y=False)

    _yc = [df["Mood_Score"].to_numpy()]
    for c in ("Confidence_Upper", "Confidence_Lower"):
        if c in df.columns:
            _yc.append(df[c].to_numpy())
    _yc.append(proj_mood)
    _all = np.concatenate([c[np.isfinite(c)] for c in _yc])
    _lo, _hi = (float(_all.min()), float(_all.max())) if len(_all) else (-100.0, 100.0)
    _pad = max((_hi - _lo) * 0.08, 2.0)
    mood_lo, mood_hi = _lo - _pad, _hi + _pad

    # ── Row 2 · Anumaan ───────────────────────────────────────────────────
    if show_an:
        # Columns are never drawn narrower than about a pixel of what is shown,
        # which runs from the first row to the end of the path.
        _span = (pd.Timestamp(proj_dates[-1]) - pd.Timestamp(df["DATE"].iloc[0])).total_seconds() * 1000.0
        anp.add_pane(fig, df, rows["anumaan"], span_ms=_span)

    # ── Row 3 · WaveTrend ─────────────────────────────────────────────────
    wt_lo = wt_hi = 0.0
    if show_wt:
        r_wt = rows["wt"]
        fig.add_trace(go.Scatter(x=df["DATE"], y=df["WT1"] - df["WT2"], mode="lines",
                                 line=dict(width=0), fill="tozeroy",
                                 fillcolor=chart_rgba("slate", 0.16),
                                 name="WT1 − WT2", hoverinfo="skip", showlegend=False),
                      row=r_wt, col=1)
        fig.add_trace(go.Scattergl(x=df["DATE"], y=df["WT2"], mode="lines",
                                   name="WT2 signal",
                                   line=dict(color=brass, width=1.1, dash="dash")),
                      row=r_wt, col=1)
        fig.add_trace(go.Scattergl(x=df["DATE"], y=df["WT1"], mode="lines",
                                   name="WT1 wave", line=dict(color=chart_color("violet"), width=1.5)),
                      row=r_wt, col=1)

        # Bands are calibrated from the full history of |WT1|: LazyBear's
        # hlc3-derived ±80 is unreachable when the source is the Mood Score.
        bands = st.session_state.get("_wt_bands")
        ob1, ob2 = ((float(bands[0]), float(bands[1])) if bands
                    else (float(WT_OB_LEVEL_1), float(WT_OB_LEVEL_2)))
        fig.add_hline(y=0, line_color=grid_rgba(0.11), line_width=1, row=r_wt, col=1)
        for lvl, colour, dash in (
            (ob1, chart_rgba("emerald", 0.40), "solid"),
            (-ob1, chart_rgba("rose", 0.40), "solid"),
            (ob2, chart_rgba("emerald", 0.22), "dot"),
            (-ob2, chart_rgba("rose", 0.22), "dot"),
        ):
            fig.add_hline(y=lvl, line_color=colour, line_width=1, line_dash=dash, row=r_wt, col=1)

        down_idx, up_idx = (np.flatnonzero(df["WT_Turn"] == k) for k in (-1, 1))
        my = max(ob1 * 0.85, 8.0)
        # Pointing the way the line turns ON SCREEN (the axis is reversed), in a neutral
        # ink: a turn is an event, and has not been shown to be a call.
        for idxs, y, symb in ((up_idx, -my, "triangle-down"),
                              (down_idx, +my, "triangle-up")):
            if len(idxs):
                fig.add_trace(go.Scatter(
                    x=df["DATE"].iloc[idxs], y=[y] * len(idxs), mode="markers",
                    marker=dict(symbol=symb, size=_TRI, color=chart_color("slate")),
                    hoverinfo="skip", showlegend=False), row=r_wt, col=1)

        w = np.concatenate([df["WT1"].to_numpy(dtype=np.float64),
                            df["WT2"].to_numpy(dtype=np.float64),
                            np.array([ob1 + 8, -ob1 - 8])])
        w = w[np.isfinite(w)]
        wmin, wmax = (float(w.min()), float(w.max())) if len(w) else (-100.0, 100.0)
        wpad = max((wmax - wmin) * 0.05, 4.0)
        wt_lo, wt_hi = wmin - wpad, wmax + wpad

    fig.update_layout(**chart_layout(height=height, show_legend=True))
    # The tapes and columns are bars: drawn over one another at their own
    # widths, never grouped side by side.
    fig.update_layout(barmode="overlay", bargap=0)
    fig.update_layout(margin_r=4)        # the index's figures keep their own room at the right
    # No second legend row is reserved here any more: chart_layout's legend stands
    # on the figure's bottom edge and Plotly keeps room for every row it wraps to.
    # secondary_y=False, or the reversed mood range is written onto the price
    # axis as well and the NIFTY trace leaves the pane entirely.
    style_axes(fig, y_title="Mood", y_range=[mood_hi, mood_lo],
               row=1, col=1, secondary_y=False)
    # The zero line stops at the last day: run to the edge, it struck out the index's label standing there.
    fig.update_yaxes(zeroline=False, row=1, col=1, secondary_y=False)
    fig.add_shape(type="line", x0=df["DATE"].iloc[0], x1=df["DATE"].iloc[-1], y0=0, y1=0, layer="below",
                  line=dict(color=grid_rgba(0.2), width=1), row=1, col=1, secondary_y=False)
    # Same axis grammar as the mood axis beside it, untitled because the legend
    # says which series reads on the right, and differing only in what must: no grid, no
    # zero line, no spike. See style_secondary_axis for why an unstyled second
    # axis is not neutral but LOUDER than the one it sits opposite.
    style_secondary_axis(fig, tickformat=",.0f", row=1, col=1)
    # Autorange on its own data; nothing about the mood scale applies to it.
    fig.update_yaxes(autorange=True, row=1, col=1, secondary_y=True)
    if show_an:
        r_an = rows["anumaan"]
        # Reversed like the mood axis above it. Ticks only across the columns'
        # range; the tapes beyond them carry their names, not a scale.
        style_axes(fig, y_title="Anumaan \u03c3", y_range=anp.Y_RANGE, row=r_an, col=1)
        fig.update_yaxes(tickvals=anp.TICKS, ticktext=anp.TICK_TEXT, zeroline=True, row=r_an, col=1)
    if show_wt:
        style_axes(fig, y_title="WaveTrend", y_range=[wt_hi, wt_lo], row=r_wt, col=1)
    # The x range is the window and its path, set rather than autoranged: Plotly
    # widens an autoranged axis to fit every annotation placed in data coordinates, and on
    # a phone the Anumaan pane's tape names (~90px) pushed every row's data into half the
    # plot. The names now sit at the pane's right edge, where they cannot move the range.
    fig.update_xaxes(range=[pd.Timestamp(df["DATE"].iloc[0]) - pd.Timedelta(hours=12),
                            pd.Timestamp(proj_dates[-1])],
                     tickformatstops=[dict(dtickrange=["M1", "M12"], value="%b\n%Y")])      # the year under its month: a phone tilted them

    # Hairlines on the row boundaries, computed from row_heights so they sit
    # exactly on them.
    cum = 1.0
    for h in heights[:-1]:
        cum -= h
        fig.add_shape(type="line", xref="paper", yref="paper", x0=0, y0=cum, x1=1, y1=cum,
                      line=dict(color=grid_rgba(0.07), width=1))

    held = ""
    if {"Confidence_Upper", "Confidence_Lower"} <= set(mood_df.columns):
        scored = (mood_df[~mood_df["Is_Warmup"].astype(bool)] if "Is_Warmup" in mood_df.columns else mood_df)
        if len(scored):
            inside = scored["Mood_Score"].between(scored["Confidence_Lower"], scored["Confidence_Upper"]).mean()
            held = f"The score has been inside the filter's band on {inside * 100:.0f}% of all days. "
    mood_label, mood_tone = sig.mood_state(float(last["Mood_Score"]))
    render_chart_panel(
        fig, key="mood-stack",
        units=f"path {n_proj} sessions" if drawn else "",
        chip=(mood_label, _TONE[mood_tone]),
        window=True,
        footer=f"{fmt.when(df['DATE'].iloc[0])} — {fmt.when(df['DATE'].iloc[-1])} · "
               f"{len(df):,} sessions · Anumaan looks {ANUMAAN_H} sessions ahead, with an "
               f"{ANUMAAN_COVER:.0f}% band. {held}"
               "Dotted: the score's usual drift back, not a forecast of NIFTY.",
    )

    # ── 2b · ANUMAAN READING ─────────────────────────────────────────────
    # The script's table as a strip: what the cone and the tapes say now, and
    # beside them this series' own record of having been right. Next to the
    # chart it reads, before the window statistics.
    if anp.available(mood_df):
        render_section_header(
            "Anumaan Reading",
            f"How far the score may move in {ANUMAAN_H} sessions, as a range. Its width is learned from its own "
            f"misses until it holds {ANUMAAN_COVER:.0f}% of the time, so the record shows that the learning works, not "
            "that the score can be forecast.",
            icon="target",
            accent="cyan",
        )
        render_kpi_strip(anp.reading_cards(mood_df, df, H=ANUMAAN_H, cover=ANUMAAN_COVER,
                                           touch=ANUMAAN_TOUCH),
                         max_cols=5, key="mood-anumaan")

    # ── 3 · STATE ─────────────────────────────────────────────────────────
    render_section_header(
        "Window Statistics",
        "The score over the selected window, with the date each extreme was set.",
        icon="bar-chart",
        accent="cyan",
    )
    render_table_panel(
        _window_stats(df), key="mood-stats",
        label_col="Series", sign_color_cols={"Last", "High", "Low", "Average"},
        col_precision={"Last": 2, "High": 2, "Low": 2, "Average": 2, "Standard deviation": 2},
        max_height=160,
    )

    # ── 4 · EVENTS ────────────────────────────────────────────────────────
    render_section_header(
        "Crossover Log",
        "The WaveTrend crossovers marked with triangles on the chart above, with the score and "
        "NIFTY on the day. Events, not calls: what NIFTY did after them has not differed "
        "reliably from one kind to the other.",
        icon="layers",
        accent="emerald",
    )
    log, crossed = _signal_log(df), int((df["WT_Turn"] != 0).sum())
    if log.empty:
        render_empty_state("No crossover in this window", "Choose a longer window on the chart above to look further back.",
                           eyebrow="Nothing to list")
    else:
        render_table_panel(
            log, key="mood-signals",
            context=f"{tf} window \u00b7 " + (f"newest {len(log)} of {crossed}" if crossed > len(log) else f"{crossed} in all"),
            sign_color_cols={"Mood"},
            col_precision={"Mood": 1, "NIFTY": 0},
            label_col="Date", max_height=340,
        )
