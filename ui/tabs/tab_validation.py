"""
Arthagati — Validation: is any of this distinguishable from chance?

Nothing here is fitted. The page answers two questions on the last 25% of the
sheet: does the score rank what NIFTY does next better than chance, and does it
do so better than the negated PE ratio — "cheap is good", with no engine at all.
Chance is the same engine run on markets nothing predicts (random_market.py): a
score built on PE earns a good part of its rho there too. See validation.py for
the measurements.

Reading order:

  1 TRUST    can this be believed?      Out-of-Sample Verdict
  2 ANCHOR   what was measured?         Holdout, random markets and baseline
  3 DETAIL   where does it live?        Holdout Rho by Horizon, beside −PE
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
    render_note,
    render_section_header,
    render_table_panel,
)
from ui.theme import chart_layout, chart_rgba, grid_rgba, style_axes


def _verdict_tone(v: str) -> str:
    return {val.VERDICT_ABOVE: "success",
            val.VERDICT_NO_EDGE: "danger"}.get(v, "warning")


def _verdict_card(r: dict) -> tuple[str, str]:
    """(title, body) for the verdict. Every claim in it is computed from the report."""
    v = r["verdict"]
    horizons = ", ".join(f"+{h}D" for h in r["validated_horizons"])
    share = r["p_value"]
    if v == val.VERDICT_INSUFFICIENT:
        shortest = min(val.VERDICT_HORIZONS)
        return "Not enough data to test", (
            f"The holdout has {r['n_holdout']:,} rows, about "
            f"{r['n_holdout'] / shortest:.1f} independent {shortest}-day windows. A verdict needs "
            f"{val.MIN_INDEPENDENT_WINDOWS:.0f}: overlapping windows make a short holdout look "
            "like far more evidence than it is.")
    chance = "" if not r["n_markets"] else (
        f"The same engine run on {r['n_markets']:,} markets nothing predicts averages "
        f"<strong>{fmt.rho(r['chance_rho'])}</strong>, because a score built on PE falls when price "
        f"falls, and inside a window a low is only a low if price rose after it.")
    if v == val.VERDICT_NO_EDGE:
        return "No edge on this holdout", (
            f"Rho <strong>{fmt.rho(r['holdout_rho'])}</strong> over {horizons}. "
            + ("The score ranked NIFTY's next returns the wrong way round. " if r["holdout_rho"] < 0 else
               "That is too small to matter, whatever chance gives. ")
            + chance)
    if v == val.VERDICT_UNTESTED:
        return "Right way round, not tested against chance", (
            f"A higher score was followed by better NIFTY returns: mean Spearman rho "
            f"<strong>{fmt.rho(r['holdout_rho'])}</strong> over {horizons}. A score built on PE earns part of that in "
            "any market, and how much has not been measured for this set of columns, so it is not evidence of an edge.")
    pe_line = ""
    if np.isfinite(r["margin"]):
        pe_line = (
            f"The PE ratio alone, turned upside down with no engine, scores "
            f"<strong>{fmt.rho(r['baseline_rho'])}</strong> on the same days. The engine is "
            f"{fmt.num(abs(r['margin']), 3)} {'ahead' if r['margin'] >= 0 else 'behind'}, and did better in "
            f"{r['blocks_ahead']} of the holdout's {r['n_blocks']} blocks")
        mc = r["margin_chance"]
        if np.isfinite(mc):
            pe_line += (f". In random markets it is {fmt.num(abs(mc), 3)} "
                        f"{'ahead' if mc >= 0 else 'behind'} on average")
    if v == val.VERDICT_UNPROVEN:
        return "Right way round, not told apart from chance", (
            f"A higher score was followed by better NIFTY returns: mean Spearman rho "
            f"<strong>{fmt.rho(r['holdout_rho'])}</strong> over {horizons}. {chance} "
            f"<strong>{share:.1%}</strong> of those markets did as well as the real one; an edge needs "
            f"{val.GATE_MAX_P_VALUE:.0%} or fewer.<br><br>Not established is not disproved. The holdout holds one "
            "or two valuation cycles, so only a large effect could pass."
            + (f"<br><br><strong>Against PE.</strong> {pe_line}, so the gap says little about either."
               if pe_line else ""))
    best = max(r["validated_horizons"], key=lambda h: r["per_horizon"][h])
    body = (
        f"<strong>Against chance, yes.</strong> A higher score has been followed by better NIFTY "
        f"returns: mean Spearman rho <strong>{fmt.rho(r['holdout_rho'])}</strong> over {horizons}, "
        f"strongest at +{best}D ({fmt.rho(r['per_horizon'][best])}). {chance} "
        f"{share:.1%} of those markets did as well (p {fmt.pvalue(share)}).<br><br>")
    if v == val.VERDICT_UNCOMPARED:
        return "Better than chance, not compared with PE", (
            body + "There is no usable PE series to compare it with, so what the engine adds is unknown.")
    if v == val.VERDICT_BELOW:
        return "The score works, and PE alone works better", (
            body + f"<strong>Against PE, no.</strong> {pe_line}. What ranks returns here is the "
            "valuation anchor. The engine turns it into a bounded score with bands and a range; "
            "on this window that costs ranking power rather than adding it.")
    if v == val.VERDICT_LEVEL:
        return "The score works, no better than PE alone", (
            body + f"<strong>Against PE, not shown.</strong> {pe_line}: a lead that size could "
            f"easily be luck (p {fmt.pvalue(r['margin_p'])}).")
    return "The score works, and beats PE alone", (
        body + f"<strong>Against PE, yes.</strong> {pe_line} (p {fmt.pvalue(r['margin_p'])}).")


@st.cache_data(max_entries=3, show_spinner=False)
def _run_validation(mood_df: pd.DataFrame, pe: np.ndarray, _chance, chance_id: tuple) -> dict:
    # chance_id stands for _chance in the cache's key.
    return val.validate(mood_df, _chance, baseline=-pe).to_dict()


def render(mood_df: pd.DataFrame, raw_df: pd.DataFrame, chance, on_ask) -> None:
    if mood_df is None or mood_df.empty or "NIFTY" not in mood_df.columns:
        render_empty_state(
            "No engine output to validate",
            "The holdout is cut from the engine's own frame, so there is nothing to "
            "score until a run completes.",
            eyebrow="Not scored")
        return

    pe = (raw_df["NIFTY50_PE"].to_numpy(dtype=float)
          if "NIFTY50_PE" in raw_df.columns else np.full(len(mood_df), np.nan))
    r = _run_validation(mood_df, pe, chance, chance_id(chance))

    margin = r["margin"]
    p_ok = r["p_value"] <= val.GATE_MAX_P_VALUE      # False for NaN
    enough = r["independent_windows"] >= val.MIN_INDEPENDENT_WINDOWS

    # ── 1 · TRUST ─────────────────────────────────────────────────────────
    render_section_header(
        "Out-of-Sample Verdict",
        "How well the score ranks what NIFTY does next on the last 25% of the sheet, "
        "against random markets and against the PE ratio with no engine. Re-scored on every "
        "run, on a window that moves forward as rows are added.",
        icon="shield",
        accent="emerald",
    )
    render_kpi_strip([
        {"label": "Holdout rho", "value": fmt.rho(r["holdout_rho"]),
         "subtext": f"{r['n_holdout']:,} rows from {fmt.when(pd.Timestamp(r['holdout_start']))}",
         "color_class": "neutral" if r["holdout_rho"] > 0 else "danger", "icon": "target"},
        {"label": "Significance", "value": f"p {fmt.pvalue(r['p_value'])}",
         "subtext": (f"{r['n_markets']:,} random markets average {fmt.rho(r['chance_rho'])}"
                     if r["n_markets"] else "chance not measured for this set"),
         "color_class": "success" if p_ok else "warning", "icon": "shield"},
        {"label": "vs −PE baseline",
         "value": fmt.rho(margin) if np.isfinite(margin) else "—",
         "subtext": f"PE alone {fmt.rho(r['baseline_rho'])}",
         "color_class": ("neutral" if not np.isfinite(margin) else
                         "success" if r["verdict"] == val.VERDICT_ABOVE else "warning"),
         "icon": "zap"},
        {"label": "Development rho", "value": fmt.rho(r["dev_rho"]),
         "subtext": f"before the holdout · p {fmt.pvalue(r['dev_p'])}", "color_class": "neutral", "icon": "chart"},
        {"label": "Indep. windows", "value": fmt.num(r["independent_windows"], 1),
         "subtext": f"gate at {val.MIN_INDEPENDENT_WINDOWS:.0f}",
         "color_class": "neutral" if enough else "warning", "icon": "layers"},
        {"label": "Verdict", "value": r["verdict"],
         "subtext": "chance, then PE alone",
         "color_class": _verdict_tone(r["verdict"]), "icon": "check-circle"},
    ], max_cols=6)

    # ── 2 · ANCHOR ────────────────────────────────────────────────────────
    validated = ", ".join(f"+{h}D" for h in r["validated_horizons"]) or "none"
    descriptive = ", ".join(f"+{h}D" for h in r["descriptive_horizons"])

    title, body = _verdict_card(r)
    render_interpretation_card(title, body, color=_verdict_tone(r["verdict"]))

    if chance is None:
        render_chance_request(on_ask, key="val-chance")

    render_note(
        f"The verdict uses <strong>{validated}</strong>"
        + (f"; <strong>{descriptive}</strong> is shown below but not tested, because "
           f"{r['n_holdout']:,} rows hold too few independent windows of that length"
           if descriptive else "")
        + (f". The random markets were measured on the sheet to {fmt.when(pd.Timestamp(chance.measured))}" if chance else "")
        + ". Nothing is fitted to this window. Keep it that way: choose a profile on its "
          "development p, not on the numbers here, or they stop being a test.")

    # ── 3 · DETAIL ────────────────────────────────────────────────────────
    render_section_header(
        "Holdout Rho by Horizon",
        "The engine beside the PE ratio alone, on the same days. Horizons outside the "
        "verdict are dimmed.",
        icon="bar-chart",
        accent="cyan",
    )
    per = {int(k): float(v) for k, v in r["per_horizon"].items()}
    hs = sorted(per)
    validated_set = set(r["validated_horizons"])
    base = {int(k): float(v) for k, v in r["baseline_per_horizon"].items()}
    x = [f"+{h}D{'' if h in validated_set else ' *'}" for h in hs]
    fig = go.Figure()
    for name, vals, colour in (("Mood Score", per, "accent"), ("−PE, no engine", base, "slate")):
        if not vals:
            continue
        fig.add_trace(go.Bar(
            x=x, y=[vals[h] for h in hs], name=name,
            marker=dict(color=[chart_rgba(colour, 0.9 if h in validated_set else 0.3) for h in hs],
                        line=dict(width=0)),
            text=[fmt.rho(vals[h], 2) for h in hs], textposition="outside",
            # The label may draw past the plot, and the axis keeps headroom so it never has to.
            cliponaxis=False,
            hovertemplate=name + " · %{x}<br>Rho: %{y:.3f}<extra></extra>"))
    fig.add_hline(y=0, line_color=grid_rgba(0.11), line_width=1)
    # A label keeps its 12px or is not drawn: on a phone Plotly shrank these past reading. The hover has each value.
    fig.update_layout(uniformtext=dict(minsize=12, mode="hide"))
    fig.update_layout(**chart_layout(height=340, show_legend=True))
    fig.update_layout(hovermode="closest", barmode="group", bargap=0.45, bargroupgap=0.08)
    style_axes(fig, y_title="Spearman rho")
    _all = [*per.values(), *base.values(), 0.0]
    _lo, _hi = min(_all), max(_all)
    _pad = (_hi - _lo or 1.0) * 0.16
    fig.update_yaxes(range=[_lo - (_pad if _lo < 0 else 0.0), _hi + (_pad if _hi > 0 else 0.0)])

    render_chart_panel(
        fig, key="val-horizons",
        context=f"From {fmt.when(pd.Timestamp(r['holdout_start']))} · verdict on {validated}",
        chip=(r["verdict"].upper(), _verdict_tone(r["verdict"])),
        footer="Asterisk: outside the verdict.",
    )
    render_table_panel(
        pd.DataFrame([{"Horizon": f"+{h}D", "Mood Score": per[h],
                       "−PE alone": base.get(h, np.nan), "Margin": per[h] - base.get(h, np.nan),
                       "Status": "In the verdict" if h in validated_set else "Descriptive"}
                      for h in hs]),
        key="val-horizon-table", label_col="Horizon",
        context="One row per evaluated forward window",
        sign_color_cols={"Margin"}, precision=3, max_height=240,
    )
