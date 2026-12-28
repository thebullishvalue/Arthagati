"""
Arthagati — Drivers: what the engine can be given, and what each column looks like.

A screener over the columns the engine accepts: how closely each follows the
valuation anchor, how much of it there is, and how it ranked
NIFTY's returns before the holdout. The columns it will not accept are listed
separately with the reason, not ranked among those that can be chosen: several
are built from NIFTY's own price and used to top the table.

Reading order:

  1 SCAN     how large is the universe?    Predictor Universe
  2 SIGNAL   which columns rank?           Screen & Ranking
  3 DETAIL   what is left out, and why?    Excluded Columns
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

import precedent as prec
import validation as val
from config import (
    CIRCULAR_COLUMNS, CORR_HALF_LIFE, DUPLICATE_COLUMNS, NON_PREDICTOR_COLS, PREDICTOR_MIN_COVERAGE,
)
from ui.components import (
    render_empty_state,
    render_kpi_strip,
    render_interpretation_card,
    render_section_header,
    render_table_panel,
)

#: How closely a column follows PE, beside the closest one. Not a rating: "Keep" and "Useful" read as one until v2.26.0.
_TIER_LABEL = {"keep": "Close", "useful": "Partial", "weak": "Slight"}

#: Horizon of the development-window rho, in sessions: the one the score ranks best at.
_DEV_H = 60


def _tier(row, max_q: float) -> str:
    if row["Likeness"] >= max_q * 0.5 and row["Coverage"] > 50:
        return "keep"
    if row["Likeness"] >= max_q * 0.2 and row["Coverage"] > 30:
        return "useful"
    return "weak"


def _why_excluded(raw_df, column: str) -> str:
    """The first eligibility rule a column fails, in the order the app applies them."""
    if column in CIRCULAR_COLUMNS:
        return "Computed from NIFTY's price, or from PE"
    if column in DUPLICATE_COLUMNS:
        return "The same as a spread that the app works out itself"
    col = raw_df[column]
    coverage = float((col.notna() & (col != 0)).mean() * 100)
    if coverage < PREDICTOR_MIN_COVERAGE:
        return f"Filled on {coverage:.0f}% of days; {PREDICTOR_MIN_COVERAGE:.0f}% needed"
    return "Too few distinct values to rank"


def _dev_rho(raw_df, column: str) -> float:
    """Spearman of the column with NIFTY's next ``_DEV_H`` sessions, before the holdout only."""
    n = len(raw_df)
    stop = n - int(round(n * val.HOLDOUT_FRACTION))
    # Stop a horizon short, so no return used here reaches into the holdout.
    window = slice(0, max(stop - _DEV_H, 0))
    fwd = prec.forward_returns(raw_df["NIFTY"].to_numpy(dtype=float), _DEV_H)
    return val._rho(raw_df[column].to_numpy(dtype=float)[window], fwd[window])


def _quality_frame(raw_df, all_vars, pe_lookup, ey_lookup) -> pd.DataFrame:
    rows = []
    for var in all_vars:
        pe_raw = float(pe_lookup.get(var, np.nan))
        ey_raw = float(ey_lookup.get(var, np.nan))
        avg = (abs(pe_raw if np.isfinite(pe_raw) else 0.0)
               + abs(ey_raw if np.isfinite(ey_raw) else 0.0)) / 2

        col = raw_df[var]
        rows.append({
            "Column": var,
            "Rho with PE": pe_raw,
            "Rho with Earnings Yield": ey_raw,
            # `col != 0` counts NaN as True in pandas, so an all-NaN column
            # used to report 100% coverage.
            "Coverage": float((col.notna() & (col != 0)).mean() * 100),
            "Likeness": float(avg),
            f"Rho, next {_DEV_H} sessions": _dev_rho(raw_df, var),
        })
    return pd.DataFrame(rows).sort_values("Likeness", ascending=False).reset_index(drop=True)


def render(raw_df, *, active_preds, available_predictors,
           calculate_anchor_correlations) -> None:
    active = set(active_preds)

    # ── Anchor health ─────────────────────────────────────────────────────
    bad = [label for col, label in (("NIFTY50_PE", "PE Ratio"),
                                    ("NIFTY50_EY", "Earnings Yield"))
           if not (col in raw_df.columns and raw_df[col].nunique() > 3
                   and raw_df[col].std() > 1e-6)]

    all_vars = list(available_predictors)
    if not all_vars:
        render_empty_state(
            "No column to choose",
            "No column in the sheet passes the rules listed on Configuration.",
            eyebrow="No columns")
        return

    pe_all = calculate_anchor_correlations(raw_df, "NIFTY50_PE", all_vars)
    ey_all = calculate_anchor_correlations(raw_df, "NIFTY50_EY", all_vars)
    pe_lookup = dict(zip(pe_all["variable"], pe_all["correlation"])) if not pe_all.empty else {}
    ey_lookup = dict(zip(ey_all["variable"], ey_all["correlation"])) if not ey_all.empty else {}

    q = _quality_frame(raw_df, all_vars, pe_lookup, ey_lookup)
    if q.empty:
        render_empty_state("Nothing to compare",
                           "No column could be compared with PE.",
                           eyebrow="No columns")
        return

    max_q = float(q["Likeness"].max()) or 1.0
    q["Follows PE"] = q.apply(lambda r: _TIER_LABEL[_tier(r, max_q)], axis=1)
    q["In use"] = np.where(q["Column"].isin(active), "Active", "Off")
    counts = q["Follows PE"].value_counts().to_dict()
    excluded = [c for c in raw_df.columns
                if c not in NON_PREDICTOR_COLS and c not in all_vars
                and pd.api.types.is_numeric_dtype(raw_df[c])]
    # Where the sheet's Earnings Yield is 100/PE, as it normally is, a rank correlation
    # with it is the PE one with its sign turned: a second column would say nothing new.
    mirrored = bool(np.nanmax(np.abs(q["Rho with PE"] + q["Rho with Earnings Yield"]), initial=0.0) < 0.01)
    if mirrored:
        q = q.drop(columns="Rho with Earnings Yield")
    q = q.drop(columns="Likeness")            # it orders the table; Rho PE says the same with its sign

    # ── 1 · SCAN ──────────────────────────────────────────────────────────
    render_section_header(
        "Columns to Choose From",
        "Every column the engine accepts, in order of how closely each follows PE, either way round. The engine "
        "weights by the same thing. It is likeness to valuation, not a sign that a column works.",
        icon="database",
    )
    if bad:
        render_interpretation_card(
            f"{' and '.join(bad)} hardly change{'s' if len(bad) == 1 else ''} in the sheet",
            "Nothing can be compared with a column that stays the same, so do not trust the figures against it below.",
            color="warning")
    render_kpi_strip([
        {"label": "To choose from", "value": str(len(q)),
         "subtext": "columns in this sheet", "color_class": "neutral", "icon": "database"},
        {"label": "Active", "value": str(len(active)),
         "subtext": "feeding the engine", "color_class": "accent", "icon": "cpu"},
        {"label": "Close", "value": str(counts.get("Close", 0)),
         "subtext": "follow PE closely", "color_class": "neutral", "icon": "check-circle",
         "tooltip": "At least half as close as the closest column."},
        {"label": "Partial", "value": str(counts.get("Partial", 0)),
         "subtext": "follow PE in part", "color_class": "neutral", "icon": "circle",
         "tooltip": "At least a fifth as close as the closest column."},
        {"label": "Slight", "value": str(counts.get("Slight", 0)),
         "subtext": "hardly follow PE", "color_class": "neutral", "icon": "minus-circle"},
        {"label": "Excluded", "value": str(len(excluded)),
         "subtext": "listed below, with why", "color_class": "neutral", "icon": "alert-triangle"},
    ], max_cols=6)

    # ── 2 · SIGNAL ────────────────────────────────────────────────────────
    render_section_header(
        "Ranking",
        "These filters change the table below and nothing else. The columns the engine reads are chosen on Configuration.",
        icon="search",
        accent="cyan",
    )
    f1, f2, f3, f4 = st.columns([3, 3, 3, 3], gap="small")
    with f1:
        tiers = st.multiselect("Follows PE", options=list(_TIER_LABEL.values()),
                               default=["Close", "Partial"],
                               help="How closely a column follows PE, beside the closest one: Close is at least half as much, "
                                    "Partial at least a fifth, Slight less.")
    with f2:
        state = st.selectbox("In use", ["All", "Active only", "Inactive only"],
                             help="Active columns are those the engine is reading now.")
    with f3:
        min_cov = st.slider("Smallest coverage, %", 0, 100, 30, step=5,
                            help=f"The share of days with a figure other than zero. The engine takes no column under "
                                 f"{PREDICTOR_MIN_COVERAGE:.0f}%.")
    with f4:
        query = st.text_input("Name contains", placeholder="e.g. YIELD",
                              help="Part of the column's name in the sheet, in capitals or not.")

    view = q.copy()
    if tiers:
        view = view[view["Follows PE"].isin(tiers)]
    if state == "Active only":
        view = view[view["In use"] == "Active"]
    elif state == "Inactive only":
        view = view[view["In use"] == "Off"]
    view = view[view["Coverage"] >= min_cov]
    if query.strip():
        view = view[view["Column"].str.contains(query.strip(), case=False, regex=False)]
    view = view.reset_index(drop=True)

    if view.empty:
        render_empty_state(
            "No column fits these filters",
            f"There are {len(q)} to choose from.",
            eyebrow="Nothing to list",
            action_label="Reset the filters above",
        )
    else:
        render_table_panel(
            view, key="dr-universe",
            context=f"{len(view)} of {len(q)} · closest to PE first",
            chip=("USES EVERY DAY", "warning"),
            label_col="Column",
            sign_color_cols=set(),
            col_precision={"Rho with PE": 2, "Rho with Earnings Yield": 2,
                           "Coverage": 0, f"Rho, next {_DEV_H} sessions": 2},
            max_height=520,
            footer=(f"Rho with PE: every day to the last, with days {CORR_HALF_LIFE} sessions back counting half. The engine works its "
                    "weights out again as it goes, from earlier days only, so they differ. "
                    f"Rho, next {_DEV_H} sessions: how well the column alone put NIFTY's next returns in order, on the "
                    "days before the holdout. Coverage: percent of days with a figure other than zero."
                    + (" Earnings Yield is 100/PE, so its rho is the same with the "
                       "sign turned." if mirrored else "")),
        )

    # ── 3 · DETAIL ────────────────────────────────────────────────────────
    if not excluded:
        return
    render_section_header(
        "Excluded Columns",
        "Columns of numbers in the sheet that the engine does not take, and the rule each one fails.",
        icon="file-text",
        accent="violet",
    )
    render_table_panel(
        pd.DataFrame([{"Column": c, "Reason": _why_excluded(raw_df, c)} for c in excluded])
        .sort_values(["Reason", "Column"]).reset_index(drop=True),
        key="dr-excluded", label_col="Column",
        context=f"{len(excluded)} columns", max_height=340,
    )
