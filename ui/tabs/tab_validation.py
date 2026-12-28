"""
Arthagati — Validation: is any of this distinguishable from chance?

Nothing here is fitted. The page answers two questions on every scored day,
ranked at once: does the score rank what NIFTY does next better than chance, and does it
do so better than the negated PE ratio — "cheap is good", with no engine at all.
Chance is the same engine run on markets nothing predicts (random_market.py): a
score built on PE earns a good part of its rho there too. See validation.py for
the measurements.

Reading order:

  1 TRUST    can this be believed?      Verdict
  2 ANCHOR   what was measured?         The rank, random markets and baseline
  3 DETAIL   where does it live?        Rho by Horizon, beside −PE
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import validation as val
from ui import format as fmt
from ui.components import (
    render_chart_panel,
    render_empty_state,
    render_interpretation_card,
    render_kpi_strip,
    chance_id,
    render_chance_request,
    render_section_header,
    render_table_panel,
)
from ui.theme import chart_layout, chart_rgba, grid_rgba, style_axes


def _verdict_tone(v: str) -> str:
    return {val.VERDICT_ABOVE: "success",
            val.VERDICT_NO_EDGE: "danger"}.get(v, "warning")


def _reach() -> str:
    """What the test can find, in words."""
    small, _, large = val.POWER
    return (f"Suppose NIFTY really earned {small}% a year more whenever it was 20% cheap: on this much history the test "
            f"would notice {val.POWER[small]:.0%} of the time. At {large}% a year it would, {val.POWER[large]:.0%} of the "
            "time (measured for PE Only). So a miss rules out a very large effect and little else.")


def _verdict_card(r: dict) -> tuple[str, str]:
    """(title, body) for the verdict. Every claim in it is computed from the report."""
    v = r["verdict"]
    horizons = fmt.horizons(r["validated_horizons"])
    share = r["p_value"]
    if v == val.VERDICT_INSUFFICIENT:
        shortest = min(val.VERDICT_HORIZONS)
        return "Not enough data to test", (
            f"The sheet has {r['n_scored']:,} scored days: {fmt.num(r['n_scored'] / shortest, 1)} windows of {shortest} sessions end to end. "
            f"A verdict needs {val.MIN_INDEPENDENT_WINDOWS:.0f}. Windows that overlap make a short history look "
            "like far more evidence than it is.")
    ranked = (f"an average rho of <strong>{fmt.rho(r['rho'])}</strong> over {horizons}, on all {r['n_scored']:,} scored days")
    chance = "" if not r["n_markets"] else (
        f"The same engine run on {r['n_markets']:,} random markets, which nothing predicts, averages <strong>{fmt.rho(r['chance_rho'])}</strong>.")
    if v == val.VERDICT_NO_EDGE:
        return "No edge", f"The score ranked NIFTY's next returns the wrong way round: {ranked}. {chance}"
    if v == val.VERDICT_UNTESTED:
        return "Right way round, not tested against chance", (
            f"A higher score was followed by better NIFTY returns: {ranked}. How much of that a market nothing predicts "
            "would show has not been measured for this set of columns, so it is not evidence of an edge.")
    pe_line = ""
    if np.isfinite(r["margin"]):
        pe_line = (f"The PE ratio alone, turned upside down with no engine, scores "
                   f"<strong>{fmt.rho(r['baseline_rho'])}</strong> on the same days: the engine is "
                   f"{fmt.num(abs(r['margin']), 3)} {'ahead' if r['margin'] >= 0 else 'behind'}")
        mc = r["margin_chance"]
        if np.isfinite(mc):
            pe_line += f". In random markets it is {fmt.num(abs(mc), 3)} {'ahead' if mc >= 0 else 'behind'} on average"
    if v == val.VERDICT_UNPROVEN:
        return "Right way round, not told apart from chance", (
            f"A higher score was followed by better NIFTY returns: {ranked}. {chance} "
            f"<strong>{share:.1%}</strong> of those markets did as well as the real one; an edge needs "
            f"{val.GATE_MAX_P_VALUE:.0%} or fewer.<br><br><strong>Not established is not disproved.</strong> {_reach()}"
            + (f"<br><br><strong>Against PE.</strong> {pe_line}." if pe_line else ""))
    body = (f"<strong>Against chance, yes.</strong> A higher score has been followed by better NIFTY returns: {ranked}. "
            f"{chance} {share:.1%} of those markets did as well (p {fmt.pvalue(share)}).<br><br>")
    if v == val.VERDICT_PICKED:
        return "It passes, on days its columns were picked from", (
            f"A higher score has been followed by better NIFTY returns: {ranked}. {chance} {share:.1%} of those markets "
            f"did as well (p {fmt.pvalue(share)}). But this set's columns were picked, or could have been, by how they "
            "ranked these same returns. Pick the best of many columns and a pass is likely even if none of them works, so "
            "this is not evidence of an edge. PE Only is the model with nothing picked."
            + (f"<br><br><strong>Against PE.</strong> {pe_line}." if pe_line else ""))
    if v == val.VERDICT_UNCOMPARED:
        return "Better than chance, not compared with PE", (
            body + "There is no usable PE series to compare it with, so what the engine adds is unknown.")
    if v == val.VERDICT_BELOW:
        return "The score works, and PE alone works better", (
            body + f"<strong>Against PE, no.</strong> {pe_line}. What ranks returns here is the "
            "valuation anchor; the engine costs ranking power rather than adding it.")
    if v == val.VERDICT_LEVEL:
        return "The score works, not shown to beat PE alone", (
            body + f"<strong>Against PE, not shown.</strong> {pe_line}: a lead that size could "
            f"be luck (p {fmt.pvalue(r['margin_p'])}).")
    return "The score works, and beats PE alone", (
        body + f"<strong>Against PE, yes.</strong> {pe_line} (p {fmt.pvalue(r['margin_p'])}).")


@st.cache_data(max_entries=3, show_spinner=False)
def _run_validation(mood_df: pd.DataFrame, pe: np.ndarray, _chance, chance_id: tuple, picked: bool) -> dict:
    # chance_id stands for _chance in the cache's key.
    return val.validate(mood_df, _chance, baseline=-pe, picked=picked).to_dict()


def render(mood_df: pd.DataFrame, raw_df: pd.DataFrame, chance, on_ask, picked: bool = False) -> None:
    if mood_df is None or mood_df.empty or "NIFTY" not in mood_df.columns:
        render_empty_state(
            "Nothing to test yet",
            "There is no Mood Score. Press Refresh data in the rail.",
            eyebrow="Not scored")
        return

    pe = (raw_df["NIFTY50_PE"].to_numpy(dtype=float)
          if "NIFTY50_PE" in raw_df.columns else np.full(len(mood_df), np.nan))
    r = _run_validation(mood_df, pe, chance, chance_id(chance), picked)

    margin = r["margin"]
    p_ok = r["p_value"] <= val.GATE_MAX_P_VALUE      # False for NaN
    enough = r["independent_windows"] >= val.MIN_INDEPENDENT_WINDOWS

    # ── 1 · TRUST ─────────────────────────────────────────────────────────
    render_section_header(
        "Verdict",
        "How well the score ranks what NIFTY does next, on every scored day at once, against "
        "random markets and against the PE ratio with no engine.",
        icon="shield",
        accent="emerald",
    )
    render_kpi_strip([
        {"label": "Rho", "value": fmt.rho(r["rho"]),
         "subtext": f"{r['n_scored']:,} scored days",
         "color_class": "danger" if r["rho"] <= 0 else "neutral", "icon": "target",
         "tooltip": "How well the score put NIFTY's next returns in order (Spearman's rank correlation): 0 is no order, +1 a "
                    "perfect one, below 0 the wrong way round. The average over the horizons in the verdict."},
        {"label": "Significance", "value": f"p {fmt.pvalue(r['p_value'])}",
         "subtext": (f"{r['n_markets']:,} random markets average {fmt.rho(r['chance_rho'])}"
                     if r["n_markets"] else "chance not measured for this set"),
         "color_class": "success" if p_ok and not picked else "warning", "icon": "shield",
         "tooltip": "The share of random markets where the same engine did at least as well. Read it as it stands only for a "
                    "model you did not pick by its results: the best of several is too good."},
        {"label": "Lead over PE alone",
         "value": fmt.rho(margin),
         "subtext": f"PE alone {fmt.rho(r['baseline_rho'])}",
         "color_class": ("neutral" if not np.isfinite(margin) else
                         "success" if r["verdict"] == val.VERDICT_ABOVE else "warning"),
         "icon": "zap",
         "tooltip": "The score's rho less that of the PE ratio with no engine, where a low PE counts as good."},
        {"label": "Holdout rho", "value": fmt.rho(r["holdout_rho"]),
         "subtext": (f"by chance {fmt.rho(r['holdout_chance'])} · p {fmt.pvalue(r['holdout_p'])}" if r["n_markets"]
                     else "chance not measured for this set"),
         "color_class": "neutral", "icon": "chart",
         "tooltip": f"The last {r['n_holdout']:,} rows, from {fmt.when(pd.Timestamp(r['holdout_start']))}, ranked inside "
                    f"{val.N_BLOCKS} blocks. The recent record, not the verdict: blocks this short miss even a large "
                    "effect, and they reward any score that falls when price falls."},
        {"label": "Separate windows", "value": fmt.num(r["independent_windows"], 1),
         "subtext": f"at least {val.MIN_INDEPENDENT_WINDOWS:.0f} needed",
         "color_class": "neutral" if enough else "warning", "icon": "layers",
         "tooltip": f"How many windows of {max(r['validated_horizons'] or r['horizons'])} sessions, the longest scored, fit end to end in the "
                    "scored days. That, not the number of days, is how much evidence there is."},
        {"label": "Verdict", "value": r["verdict"],
         "subtext": "against chance, then PE alone",
         "color_class": _verdict_tone(r["verdict"]), "icon": "check-circle"},
    ], max_cols=6)

    # ── 2 · ANCHOR ────────────────────────────────────────────────────────
    validated = fmt.horizons(r["validated_horizons"]) or "no horizon"

    title, body = _verdict_card(r)
    render_interpretation_card(title, body, color=_verdict_tone(r["verdict"]))

    if chance is None:
        render_chance_request(on_ask, key="val-chance")

    # ── 3 · DETAIL ────────────────────────────────────────────────────────
    render_section_header(
        "Rho by Horizon",
        "The engine beside the PE ratio alone, on the same days.",
        icon="bar-chart",
        accent="cyan",
    )
    per = {int(k): float(v) for k, v in r["per_horizon"].items()}
    hs = sorted(per)
    validated_set = set(r["validated_horizons"])
    base = {int(k): float(v) for k, v in r["baseline_per_horizon"].items()}
    x = [f"{h}{'' if h in validated_set else ' *'}" for h in hs]
    fig = go.Figure()
    for name, vals, colour in (("Mood Score", per, "accent"), ("PE alone, no engine", base, "slate")):
        if not vals:
            continue
        fig.add_trace(go.Bar(
            x=x, y=[vals[h] for h in hs], name=name,
            marker=dict(color=[chart_rgba(colour, 0.9 if h in validated_set else 0.3) for h in hs],
                        line=dict(width=0)),
            text=[fmt.rho(vals[h], 2) for h in hs], textposition="outside",
            # The label may draw past the plot, and the axis keeps headroom so it never has to.
            cliponaxis=False,
            customdata=hs, hovertemplate=name + " · next %{customdata} sessions<br>Rho: %{y:.3f}<extra></extra>"))
    fig.add_hline(y=0, line_color=grid_rgba(0.11), line_width=1)
    # A label keeps its 12px or is not drawn: on a phone Plotly shrank these past reading. The hover has each value.
    fig.update_layout(uniformtext=dict(minsize=12, mode="hide"))
    fig.update_layout(**chart_layout(height=340, show_legend=True))
    fig.update_layout(hovermode="closest", barmode="group", bargap=0.45, bargroupgap=0.08)
    style_axes(fig, y_title="Rho", x_title="Sessions ahead")
    fig.update_xaxes(type="category")          # "20" is a name here, not a place on a scale
    _all = [*per.values(), *base.values(), 0.0]
    _lo, _hi = min(_all), max(_all)
    _pad = (_hi - _lo or 1.0) * 0.16
    fig.update_yaxes(range=[_lo - (_pad if _lo < 0 else 0.0), _hi + (_pad if _hi > 0 else 0.0)])

    render_chart_panel(
        fig, key="val-horizons",
        context=f"{r['n_scored']:,} scored days · verdict on {validated}",
        chip=(r["verdict"].upper(), _verdict_tone(r["verdict"])),
        footer="PE alone counts a low PE as good. Asterisk, and dimmed: not part of the verdict."
               + (f" The random markets were measured on the sheet to {fmt.when(pd.Timestamp(chance.measured))}." if chance else ""),
    )
    render_table_panel(
        pd.DataFrame([{"Sessions ahead": h, "Mood Score": per[h],
                       "PE alone": base.get(h, np.nan), "Lead over PE": per[h] - base.get(h, np.nan),
                       "Verdict": "Counted" if h in validated_set else "Not counted"}
                      for h in hs]),
        key="val-horizon-table", label_col="Sessions ahead",
        context="Rho at each horizon",
        sign_color_cols={"Lead over PE"}, precision=3, col_precision={"Sessions ahead": 0}, max_height=240,
    )
