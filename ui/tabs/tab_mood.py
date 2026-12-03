"""
Arthagati — Mood Engine: the reading, and how the score got there.

This is the app's front door: the instrument, and everything read off it.

Reading order — the house convention every page follows:

  1 TRUST   under what conditions?             Regime Diagnostics
  2 ANCHOR  the instrument itself              Mood Score & Studies
            how far it can go, and was that    Anumaan Reading
            true here?
  3 STATE   what the window contains           Window Statistics
  4 DETAIL  what the oscillator is made of     MSF Decomposition
  5 EVENTS  what it has fired                  Signal Log

Window statistics and the MSF decomposition are ADJACENT on purpose: the
statistics table's last row is the MSF spread, and the decomposition breaks
that exact number into its four components. A number and its explanation
cannot have an unrelated block between them, which is where the signal log
used to sit. The log closes the page instead — it is a dated ledger rather
than a summary, and a ledger belongs at the end.

The four-pane stack:

  Row 1 · Mood Score   Kalman-smoothed sentiment, 95% band, OU forward projection,
                       with NIFTY on a second axis; Anumaan's landing band, and its
                       forward cone and touch levels from the last row
  Row 2 · Anumaan      anumaan.pine on the Mood Score: the surprise against the
                       learned landing band, with the trend, ladder, risk and
                       risk-momentum tapes (ui/anumaan_pane.py)
  Row 3 · MSF Spread   Four-component oscillator, OB/OS zones, divergence marks
  Row 4 · WaveTrend    LazyBear oscillator on the Mood Score itself, crossovers

Anumaan sits directly under the score because it is ABOUT the score: its
columns are the score's own move, measured against what it was forecast to
move. MSF and WaveTrend are oscillators built from it and from the index, and
follow it.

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
    ANUMAAN_COVER, ANUMAAN_H, ANUMAAN_TOUCH,
    MSF_OB_LEVEL_1, MSF_OB_LEVEL_2, MSF_OS_LEVEL_1, MSF_OS_LEVEL_2,
    MSF_SIGNAL_Y, WT_OB_LEVEL_1, WT_OB_LEVEL_2,
)
from ui import anumaan_pane as anp
from ui import format as fmt
from ui import signals as sig
from ui.components import (
    render_chart_panel,
    render_kpi_strip,
    render_note,
    render_section_header,
    render_table_panel,
)
from ui.signals import REGIME_TONE
from ui.theme import (
    chart_color, chart_layout, chart_rgba, grid_rgba, style_axes,
    style_secondary_axis,
)

_TRI = 9  # marker size, shared by divergence and crossover glyphs

#: The stack, by pane count: row heights, figure height, gap between rows.
#: The mood pane keeps about the height it had in the three-pane stack.
_STACK = {
    2: ([0.65, 0.35], 560, 0.06),
    3: ([0.50, 0.25, 0.25], 760, 0.045),
    4: ([0.40, 0.22, 0.19, 0.19], 960, 0.035),
}
#: ui.signals speaks in semantic tones; the card system speaks in CSS
#: modifier names. One table translates, so neither has to know the other.
_TONE = {"pos": "success", "neg": "danger", "warn": "warning",
         "info": "info", "neutral": "neutral"}


def _state_cards(last) -> list[dict]:
    """The regime classifiers, as KPI cards.

    These were a three-column table on the page that used to precede this one:
    diagnostic, value, and a sentence explaining how to read it. Five rows of
    two short values and a caption is a strip, not a table — nothing in it is
    compared DOWN a column, which is the only thing a table buys. As cards the
    reading and its interpretation sit on the same object, and the row can be
    scanned for a tone in one pass without reading a word of it.
    """
    hurst = float(last.get("Hurst", np.nan))
    entropy = float(last.get("Market_Entropy", np.nan))
    regime = str(last.get("Regime", "Unknown"))
    h_label, h_tone = sig.hurst_state(hurst)
    e_label, e_tone = sig.entropy_state(entropy)
    _, regime_tone = REGIME_TONE.get(regime, REGIME_TONE["Unknown"])
    return [
        {"label": "Regime", "value": regime, "subtext": "Hurst x entropy, 90d",
         "color_class": regime_tone, "icon": "compass",
         "tooltip": "Both axes split at their own EXPANDING MEDIAN, not at a "
                    "fixed 0.5. Hurst on the mood score sits far above 0.5 for "
                    "most of its history, so the theoretical boundary collapsed "
                    "the four quadrants into one."},
        {"label": "Hurst exponent", "value": fmt.num(hurst, 2),
         "subtext": f"{h_label.title()} \u00b7 above 0.55 trends, below 0.45 reverts",
         "color_class": _TONE[h_tone], "icon": "trending-up"},
        {"label": "Market entropy", "value": fmt.num(entropy, 2),
         "subtext": f"{e_label.title()} \u00b7 higher is less structured",
         "color_class": _TONE[e_tone], "icon": "zap"},
        {"label": "OU half-life", "value": fmt.days(last.get("OU_Half_Life")),
         "subtext": "Time to revert halfway to equilibrium",
         "color_class": "neutral", "icon": "cpu"},
        {"label": "OU equilibrium", "value": fmt.num(last.get("OU_Mu"), 3, signed=True),
         "subtext": "Long-run mean, in the engine's own units",
         "color_class": "neutral", "icon": "target"},
    ]


def _signal_log(df: pd.DataFrame, msf: pd.DataFrame, limit: int = 14) -> pd.DataFrame:
    """Divergences and crossovers as a dated list, newest first.

    The panes above draw these as triangles the reader has to hunt for across
    an 800px stack. The log is the same events with the state at the time,
    which is how a desk consumes them: the chart says WHERE a signal is, the
    log says WHAT it was. Both read from ui.signals, so they cannot disagree
    about how many there are.
    """
    events: list[tuple[int, str, str]] = []
    spread = pd.Series(msf["msf_spread"].to_numpy(), index=df.index)
    bull, bear = sig.msf_divergences(df["Mood_Score"], spread)
    events += [(i, "MSF divergence", "Bullish") for i in bull]
    events += [(i, "MSF divergence", "Bearish") for i in bear]
    if "WT1" in df.columns and "WT2" in df.columns:
        g, r = sig.wt_crossovers(df["WT1"].to_numpy(dtype=float),
                                 df["WT2"].to_numpy(dtype=float))
        events += [(i, "WaveTrend cross", "Bullish") for i in g]
        events += [(i, "WaveTrend cross", "Bearish") for i in r]
    if not events:
        return pd.DataFrame()
    events.sort(key=lambda e: e[0], reverse=True)
    return pd.DataFrame([{
        "Date": df["DATE"].iloc[i].date(),
        "Event": kind,
        "Direction": direction,
        "Mood": float(df["Mood_Score"].iloc[i]),
        "NIFTY": float(df["NIFTY"].iloc[i]),
    } for i, kind, direction in events[:limit]])


def _window_stats(df: pd.DataFrame, msf: pd.DataFrame) -> pd.DataFrame:
    """Window statistics as a table, not four metric cards.

    Four cards for four related statistics of one series is a KPI strip that
    should have been a table: the reader wants to compare high against low
    against mean, and cards put a border through every comparison.
    """
    dates = df["DATE"].to_numpy()
    rows = []
    for label, arr in (("Mood Score", df["Mood_Score"].to_numpy(dtype=float)),
                       ("MSF Spread", msf["msf_spread"].to_numpy(dtype=float))):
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
            "Mean": float(np.nanmean(vals)), "Sigma": float(np.nanstd(vals)),
        })
    return pd.DataFrame(rows)


def _msf_components(msf: pd.DataFrame, idx: int) -> pd.DataFrame:
    rows = []
    for name, label in (("momentum", "Momentum"), ("structure", "Structure"),
                        ("regime", "Regime"), ("flow", "Flow")):
        if name not in msf.columns:
            continue
        rows.append({
            "Component": label,
            "Now": float(msf[name].iloc[idx]),
            "Window mean": float(msf[name].mean()),
            "Window sigma": float(msf[name].std()),
        })
    return pd.DataFrame(rows)


def render(mood_df, msf_df, *, timeframes, mood_scale, ou_proj_days) -> None:
    tf = st.session_state.get("tf_selected", "1Y")
    mask = sig.window(mood_df, timeframes, tf)
    df = mood_df.loc[mask].copy()
    msf_filtered = msf_df.loc[mask.to_numpy()].copy()

    # A very short window — a fresh sheet, or a window over a holiday break —
    # still needs enough points to draw.
    if len(df) < 2:
        df = mood_df.tail(min(len(mood_df), 30)).copy()
        msf_filtered = msf_df.tail(len(df)).copy()

    last_row = mood_df.iloc[-1]

    # ── 1 · TRUST ─────────────────────────────────────────────────────────
    render_section_header(
        "Regime Diagnostics",
        "The classifiers the reading sits inside. They do not say which way the "
        "market goes; they say whether a mean-reverting valuation score is the "
        "right instrument to be reading right now.",
        icon="cpu",
        accent="violet",
    )
    render_kpi_strip(_state_cards(last_row), max_cols=5, key="mood-state")

    # ── 2 · ANCHOR ────────────────────────────────────────────────────────
    render_section_header(
        "Mood Score & Studies",
        "The Kalman-smoothed score with its 95% band, its Ornstein-Uhlenbeck projection "
        f"and Anumaan's learned {ANUMAAN_COVER:.0f}% cone; under it, Anumaan's surprise "
        "pane (how far the score moved against what it was forecast to move, with its "
        "trend and risk tapes), the oscillator that confirms or contradicts it, and a "
        "WaveTrend on the score itself. Bearish is plotted ABOVE the axis on every "
        "signal pane.",
        icon="activity",
    )

    if df.empty:
        render_note("No observations in this window. Select a longer one on the panel "
                    "header, or check that the sheet carries rows for this period.")
        return

    show_wt = "WT1" in df.columns and "WT2" in df.columns
    show_an = anp.available(df)
    accent, slate, brass = chart_color("accent"), chart_color("slate"), chart_color("amber")
    long_c, short_c = chart_color("emerald"), chart_color("rose")

    # The panes, in order. Anumaan directly under the score it reads, then the
    # oscillators. Row 1 carries a secondary axis for the index; the others do not.
    panes = ["mood"] + (["anumaan"] if show_an else []) + ["msf"] + (["wt"] if show_wt else [])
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
                                 line=dict(width=0), showlegend=False, hoverinfo="skip",
                                 fill="tonexty", fillcolor=chart_rgba("accent", 0.12),
                                 name="95% band"),
                      row=1, col=1, secondary_y=False)

    # NIFTY first, so the mood line and its band draw OVER the price rather
    # than under it — the score is the subject of this pane, the index is the
    # reference it is read against.
    # Dimmer and thinner than any signal on the figure, and deliberately the
    # same slate at lower alpha rather than a colour of its own: NIFTY is the
    # REFERENCE this pane is read against, not a fifth series competing with
    # the four that carry claims. At full weight it read as one.
    fig.add_trace(go.Scattergl(x=df["DATE"], y=df["NIFTY"], mode="lines",
                               name="NIFTY 50",
                               line=dict(color=chart_rgba("slate", 0.55), width=1.0)),
                  row=1, col=1, secondary_y=True)
    fig.add_trace(go.Scattergl(x=df["DATE"], y=df["Mood_Score"], mode="lines",
                               name="Mood Score", line=dict(color=accent, width=1.6)),
                  row=1, col=1, secondary_y=False)
    fig.add_hline(y=0, line_color=grid_rgba(0.11), line_width=1, row=1, col=1,
                  secondary_y=False)

    last = df.iloc[-1]

    # ── OU forward projection (maths unchanged) ───────────────────────────
    ou_theta = float(last.get("OU_Theta", 0.05))
    ou_mu = float(last.get("OU_Mu", 0.0))
    ou_sigma = float(last.get("OU_Sigma", 1.0))
    ou_std = ou_sigma / np.sqrt(2.0 * max(ou_theta, 1e-4))
    proj_dates = pd.date_range(start=last["DATE"], periods=ou_proj_days + 1, freq="D")[1:]
    proj_n = np.arange(1, ou_proj_days + 1, dtype=np.float64)
    x_now = last["Mood_Score"] / mood_scale * max(ou_std, 1e-6) + ou_mu
    proj_ou = ou_mu + (x_now - ou_mu) * np.exp(-ou_theta * proj_n)
    proj_mood = np.clip((proj_ou - ou_mu) / max(ou_std, 1e-6) * mood_scale, -100, 100)

    fig.add_trace(go.Scatter(x=proj_dates, y=proj_mood, mode="lines",
                             name="OU projection",
                             line=dict(color=accent, width=1.2, dash="dot"), opacity=0.6),
                  row=1, col=1, secondary_y=False)

    _yc = [df["Mood_Score"].to_numpy()]
    for c in ("Confidence_Upper", "Confidence_Lower"):
        if c in df.columns:
            _yc.append(df[c].to_numpy())
    _yc.append(proj_mood)
    # Anumaan on the score: the landing band, the forward cone, the touch levels.
    if show_an:
        _yc += anp.add_overlay(fig, df, H=ANUMAAN_H, cover=ANUMAAN_COVER,
                               touch=ANUMAAN_TOUCH, row=1)
    _all = np.concatenate([c[np.isfinite(c)] for c in _yc])
    _lo, _hi = (float(_all.min()), float(_all.max())) if len(_all) else (-100.0, 100.0)
    _pad = max((_hi - _lo) * 0.08, 2.0)
    mood_lo, mood_hi = _lo - _pad, _hi + _pad

    # ── Row 2 · Anumaan ───────────────────────────────────────────────────
    if show_an:
        # Columns are never drawn narrower than about a pixel of what is shown,
        # which runs from the first row to the end of the OU projection.
        _span = (pd.Timestamp(proj_dates[-1]) - pd.Timestamp(df["DATE"].iloc[0])).total_seconds() * 1000.0
        anp.add_pane(fig, df, rows["anumaan"], span_ms=_span)

    # ── Row 3 · MSF Spread ────────────────────────────────────────────────
    r_msf = rows["msf"]
    msf_values = msf_filtered["msf_spread"].to_numpy()
    fig.add_trace(go.Scattergl(x=df["DATE"], y=msf_values, mode="lines",
                               name="MSF Spread", line=dict(color=slate, width=1.4)),
                  row=r_msf, col=1)
    fig.add_hline(y=0, line_color=grid_rgba(0.11), line_width=1, row=r_msf, col=1)
    for lvl, colour, dash in (
        (MSF_OB_LEVEL_1, chart_rgba("rose", 0.40), "solid"),
        (MSF_OS_LEVEL_1, chart_rgba("emerald", 0.40), "solid"),
        (MSF_OB_LEVEL_2, chart_rgba("rose", 0.22), "dot"),
        (MSF_OS_LEVEL_2, chart_rgba("emerald", 0.22), "dot"),
    ):
        fig.add_hline(y=lvl, line_color=colour, line_width=1, line_dash=dash, row=r_msf, col=1)

    bull_idx, bear_idx = sig.msf_divergences(
        df["Mood_Score"], pd.Series(msf_values, index=df.index))
    for idxs, y, symb, colour, name in (
        (bear_idx, +MSF_SIGNAL_Y, "triangle-down", short_c, "Bearish divergence"),
        (bull_idx, -MSF_SIGNAL_Y, "triangle-up", long_c, "Bullish divergence"),
    ):
        if len(idxs):
            fig.add_trace(go.Scatter(
                x=df["DATE"].iloc[idxs], y=[y] * len(idxs), mode="markers", name=name,
                marker=dict(symbol=symb, size=_TRI, color=colour),
                hoverinfo="skip", showlegend=False), row=r_msf, col=1)

    _fin = msf_values[np.isfinite(msf_values)]
    _mlo = min(float(_fin.min()), MSF_OS_LEVEL_1 - 0.5) if len(_fin) else MSF_OS_LEVEL_1 - 0.5
    _mhi = max(float(_fin.max()), MSF_OB_LEVEL_1 + 0.5) if len(_fin) else MSF_OB_LEVEL_1 + 0.5
    _mpad = max((_mhi - _mlo) * 0.05, 0.5)

    # ── Row 4 · WaveTrend ─────────────────────────────────────────────────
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
                                   name="WT1 wave", line=dict(color=accent, width=1.5)),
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

        g_idx, r_idx = sig.wt_crossovers(df["WT1"].to_numpy(dtype=np.float64),
                                         df["WT2"].to_numpy(dtype=np.float64))
        my = max(ob1 * 0.85, 8.0)
        for idxs, y, symb, colour in ((r_idx, -my, "triangle-down", short_c),
                                      (g_idx, +my, "triangle-up", long_c)):
            if len(idxs):
                fig.add_trace(go.Scatter(
                    x=df["DATE"].iloc[idxs], y=[y] * len(idxs), mode="markers",
                    marker=dict(symbol=symb, size=_TRI, color=colour),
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
    # Room for a SECOND legend row. Six or seven entries wrap on a tablet, Plotly
    # then grows the bottom margin itself, the plot shrinks, and the legend's
    # offset (a fraction of the plot's height) shrinks with it, which put the
    # legend into the date ticks. Reserved up front, nothing is resized.
    if sum(1 for tr in fig.data if tr.showlegend is not False) > 4:
        _h, _t = fig.layout.height, fig.layout.margin.t or 0
        _b = (fig.layout.margin.b or 0) + 22
        fig.update_layout(margin_b=_b, legend_y=-(30.0 / max(_h - _t - _b, 1)))
    # secondary_y=False, or the reversed mood range is written onto the price
    # axis as well and the NIFTY trace leaves the pane entirely.
    style_axes(fig, y_title="Mood", y_range=[mood_hi, mood_lo],
               row=1, col=1, secondary_y=False)
    # Same axis grammar as the mood axis beside it — same tick face, same
    # title face, same standoff — differing only in what must: no grid, no
    # zero line, no spike. See style_secondary_axis for why an unstyled second
    # axis is not neutral but LOUDER than the one it sits opposite.
    style_secondary_axis(fig, title="NIFTY 50", tickformat=",.0f", row=1, col=1)
    # Autorange on its own data; nothing about the mood scale applies to it.
    fig.update_yaxes(autorange=True, row=1, col=1, secondary_y=True)
    if show_an:
        r_an = rows["anumaan"]
        # Reversed like the mood axis above it. Ticks only across the columns'
        # range; the tapes beyond them carry their names, not a scale.
        style_axes(fig, y_title="Anumaan \u03c3", y_range=anp.Y_RANGE, row=r_an, col=1)
        fig.update_yaxes(tickvals=anp.TICKS, ticktext=anp.TICK_TEXT, zeroline=True, row=r_an, col=1)
    style_axes(fig, y_title="MSF", y_range=[_mlo - _mpad, _mhi + _mpad], row=r_msf, col=1)
    if show_wt:
        style_axes(fig, y_title="WaveTrend", y_range=[wt_hi, wt_lo], row=r_wt, col=1)

    # Hairlines on the row boundaries, computed from row_heights so they sit
    # exactly on them.
    cum = 1.0
    for h in heights[:-1]:
        cum -= h
        fig.add_shape(type="line", xref="paper", yref="paper", x0=0, y0=cum, x1=1, y1=cum,
                      line=dict(color=grid_rgba(0.07), width=1))

    mood_label, mood_tone = sig.mood_state(float(last["Mood_Score"]))
    render_chart_panel(
        fig, key="mood-stack",
        units=f"OU projection {ou_proj_days}D",
        chip=(mood_label, _TONE[mood_tone]),
        window=True,
        footer=f"{fmt.when(df['DATE'].iloc[0])} — {fmt.when(df['DATE'].iloc[-1])} · "
               f"{len(df):,} observations · Anumaan: {ANUMAAN_H}-session horizon, "
               f"{ANUMAAN_COVER:.0f}% cone, {ANUMAAN_TOUCH:.0f}% touch levels · MSF bands fixed at "
               f"±{MSF_OB_LEVEL_1:.0f} and ±{MSF_OB_LEVEL_2:.0f}.",
    )

    # ── 2b · ANUMAAN READING ─────────────────────────────────────────────
    # The script's table as a strip: what the cone and the tapes say now, and
    # beside them this series' own record of having been right. Next to the
    # chart it reads, before the window statistics, which keep their place
    # beside the MSF decomposition they lead into.
    if anp.available(mood_df):
        render_section_header(
            "Anumaan Reading",
            f"anumaan.pine on the Mood Score. How far the score can go in {ANUMAAN_H} sessions, "
            "stated as a probability, and how often that has been true on this series. It "
            "does not call direction: the cone is a range, and its width is learned here, "
            "not assumed.",
            icon="target",
            accent="cyan",
        )
        render_kpi_strip(anp.reading_cards(mood_df, df, H=ANUMAAN_H, cover=ANUMAAN_COVER,
                                           touch=ANUMAAN_TOUCH),
                         max_cols=5, key="mood-anumaan")

    # ── 3 · STATE ─────────────────────────────────────────────────────────
    render_section_header(
        "Window Statistics",
        "Both series over the selected window, with the date each extreme was set.",
        icon="bar-chart",
        accent="cyan",
    )
    render_table_panel(
        _window_stats(df, msf_filtered), key="mood-stats",
        label_col="Series", sign_color_cols={"Last", "High", "Low", "Mean"},
        col_precision={"Last": 2, "High": 2, "Low": 2, "Mean": 2, "Sigma": 2},
        max_height=160,
    )

    # ── 4 · DETAIL ────────────────────────────────────────────────────────
    render_section_header(
        "MSF Decomposition",
        "What the oscillator is currently made of. Weights are inverse-variance and "
        "auto-calibrated, so a component with no variance is excluded rather than "
        "capturing all of the weight.",
        icon="layers",
        accent="violet",
    )
    idx = min(len(msf_filtered) - 1, len(df) - 1)
    render_table_panel(
        _msf_components(msf_filtered, idx), key="mood-msf-parts",
        label_col="Component", sign_color_cols={"Now", "Window mean"},
        precision=2, max_height=180,
    )

    # ── 5 · EVENTS ────────────────────────────────────────────────────────
    render_section_header(
        "Signal Log",
        "The divergence and crossover events the stack above marks with triangles, "
        "as a dated ledger. The chart says where a signal is; the log says what "
        "it was, and what the market looked like at the time.",
        icon="layers",
        accent="emerald",
    )
    log = _signal_log(df, msf_filtered)
    if log.empty:
        render_note("No divergences or crossovers in this window. Both are sparse by "
                    "construction \u2014 widen the window on the panel above to look "
                    "further back.")
    else:
        render_table_panel(
            log, key="mood-signals",
            context=f"{tf} window \u00b7 {len(log)} shown",
            sign_color_cols={"Mood"},
            col_precision={"Mood": 1, "NIFTY": 0},
            label_col="Date", max_height=340,
        )
