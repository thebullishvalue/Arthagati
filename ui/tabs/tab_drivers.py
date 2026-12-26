"""
Arthagati — Drivers: what the engine can be given, and what each column looks like.

A screener over the columns the engine accepts: how closely each follows the
valuation anchor, how noisy it is, how much of it there is, and how it ranked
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
    CIRCULAR_COLUMNS, DUPLICATE_COLUMNS, NON_PREDICTOR_COLS, PREDICTOR_MIN_COVERAGE,
)
from ui.components import (
    render_empty_state,
    render_kpi_strip,
    render_note,
    render_section_header,
    render_table_panel,
)

_TIER_LABEL = {"keep": "Keep", "useful": "Useful", "weak": "Weak"}

#: Horizon of the development-window rho, in sessions: the one the score ranks best at.
_DEV_H = 60


def _tier(row, max_q: float) -> str:
    if row["Quality"] >= max_q * 0.5 and row["Coverage"] > 50:
        return "keep"
    if row["Quality"] >= max_q * 0.2 and row["Coverage"] > 30:
        return "useful"
    return "weak"


def _why_excluded(raw_df, column: str) -> str:
    """The first eligibility rule a column fails, in the order the app applies them."""
    if column in CIRCULAR_COLUMNS:
        return "Computed from NIFTY's price, or from the anchor"
    if column in DUPLICATE_COLUMNS:
        return "Duplicates a spread the app derives"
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


def _quality_frame(raw_df, all_vars, pe_lookup, ey_lookup, entropy_fn) -> pd.DataFrame:
    rows = []
    for var in all_vars:
        pe_raw = float(pe_lookup.get(var, np.nan))
        ey_raw = float(ey_lookup.get(var, np.nan))
        avg = (abs(pe_raw if np.isfinite(pe_raw) else 0.0)
               + abs(ey_raw if np.isfinite(ey_raw) else 0.0)) / 2

        # First differences, not pct_change. Several predictors cross zero by
        # construction (both term spreads, the deviation pairs), and a
        # near-zero denominator produced changes of several hundred x, which
        # dominated the histogram bin width and corrupted the entropy.
        diffs = raw_df[var].diff().dropna().to_numpy()
        entropy = entropy_fn(diffs) if len(diffs) > 10 else 0.5
        col = raw_df[var]
        rows.append({
            "Variable": var,
            "Rho PE": pe_raw,
            "Rho EY": ey_raw,
            "Entropy": float(entropy),
            # `col != 0` counts NaN as True in pandas, so an all-NaN column
            # used to report 100% coverage.
            "Coverage": float((col.notna() & (col != 0)).mean() * 100),
            "Quality": float(avg * max(1.0 - entropy, 0.1)),
            f"Dev rho +{_DEV_H}D": _dev_rho(raw_df, var),
        })
    return pd.DataFrame(rows).sort_values("Quality", ascending=False).reset_index(drop=True)


def render(raw_df, *, active_preds, available_predictors,
           calculate_anchor_correlations, shannon_entropy) -> None:
    active = set(active_preds)

    # ── Anchor health ─────────────────────────────────────────────────────
    bad = [label for col, label in (("NIFTY50_PE", "PE Ratio"),
                                    ("NIFTY50_EY", "Earnings Yield"))
           if not (col in raw_df.columns and raw_df[col].nunique() > 3
                   and raw_df[col].std() > 1e-6)]

    all_vars = list(available_predictors)
    if not all_vars:
        render_empty_state(
            "No eligible numeric columns",
            "No column in the sheet passes the eligibility rules on Configuration.",
            eyebrow="Empty universe")
        return

    pe_all = calculate_anchor_correlations(raw_df, "NIFTY50_PE", all_vars)
    ey_all = calculate_anchor_correlations(raw_df, "NIFTY50_EY", all_vars)
    pe_lookup = dict(zip(pe_all["variable"], pe_all["correlation"])) if not pe_all.empty else {}
    ey_lookup = dict(zip(ey_all["variable"], ey_all["correlation"])) if not ey_all.empty else {}

    q = _quality_frame(raw_df, all_vars, pe_lookup, ey_lookup, shannon_entropy)
    if q.empty:
        render_empty_state("No measurable predictors",
                           "Every eligible column resolved to a zero-quality score.",
                           eyebrow="Empty universe")
        return

    max_q = float(q["Quality"].max()) or 1.0
    q["Tier"] = q.apply(lambda r: _TIER_LABEL[_tier(r, max_q)], axis=1)
    q["State"] = np.where(q["Variable"].isin(active), "Active", "Off")
    counts = q["Tier"].value_counts().to_dict()
    excluded = [c for c in raw_df.columns
                if c not in NON_PREDICTOR_COLS and c not in all_vars
                and pd.api.types.is_numeric_dtype(raw_df[c])]
    # Where the sheet's Earnings Yield is 100/PE, as it normally is, a rank correlation
    # with it is the PE one with its sign turned: a second column would say nothing new.
    mirrored = bool(np.nanmax(np.abs(q["Rho PE"] + q["Rho EY"]), initial=0.0) < 0.01)
    if mirrored:
        q = q.drop(columns="Rho EY")

    # ── 1 · SCAN ──────────────────────────────────────────────────────────
    render_section_header(
        "Predictor Universe",
        "Every column the engine accepts, ranked by the shape it weights with: how closely "
        "the column follows the PE anchor, less how noisy its daily changes are. Quality is "
        "likeness to valuation, not proof of an edge.",
        icon="database",
    )
    if bad:
        render_note(
            f"<strong>{', '.join(bad)}</strong> carries insufficient variance in the "
            "source data, so every correlation measured against it is unreliable. If "
            "Earnings Yield is empty in the sheet it is auto-derived from PE "
            "(1/PE × 100).")
    render_kpi_strip([
        {"label": "Universe", "value": str(len(q)),
         "subtext": "columns you can choose", "color_class": "neutral", "icon": "database"},
        {"label": "Active", "value": str(len(active)),
         "subtext": "feeding the engine", "color_class": "accent", "icon": "cpu"},
        {"label": "Keep", "value": str(counts.get("Keep", 0)),
         "subtext": "follows PE, low noise", "color_class": "neutral", "icon": "check-circle"},
        {"label": "Useful", "value": str(counts.get("Useful", 0)),
         "subtext": "follows PE in part", "color_class": "neutral", "icon": "circle"},
        {"label": "Weak", "value": str(counts.get("Weak", 0)),
         "subtext": "little likeness, or noisy", "color_class": "neutral", "icon": "minus-circle"},
        {"label": "Excluded", "value": str(len(excluded)),
         "subtext": "listed below, with why", "color_class": "neutral", "icon": "alert-triangle"},
    ], max_cols=6)

    # ── 2 · SIGNAL ────────────────────────────────────────────────────────
    render_section_header(
        "Screen & Ranking",
        "Filters apply to the ranked table below and to nothing else — the engine "
        "keeps running on the active set whatever is screened here.",
        icon="search",
        accent="cyan",
    )
    f1, f2, f3, f4 = st.columns([3, 3, 3, 3], gap="small")
    with f1:
        tiers = st.multiselect("Tier", options=list(_TIER_LABEL.values()),
                               default=["Keep", "Useful"])
    with f2:
        state = st.selectbox("State", ["All", "Active only", "Inactive only"])
    with f3:
        min_cov = st.slider("Min coverage %", 0, 100, 30, step=5)
    with f4:
        query = st.text_input("Name contains", placeholder="e.g. YIELD")

    view = q.copy()
    if tiers:
        view = view[view["Tier"].isin(tiers)]
    if state == "Active only":
        view = view[view["State"] == "Active"]
    elif state == "Inactive only":
        view = view[view["State"] == "Off"]
    view = view[view["Coverage"] >= min_cov]
    if query.strip():
        view = view[view["Variable"].str.contains(query.strip(), case=False, regex=False)]
    view = view.reset_index(drop=True)

    if view.empty:
        render_empty_state(
            "No variables match this screen",
            f"Widen the tier selection or lower the coverage floor. "
            f"{len(q)} variables exist in the universe.",
            eyebrow="Empty screen",
            action_label="Reset the filters above",
        )
    else:
        render_table_panel(
            view, key="dr-universe",
            context=f"{len(view)} of {len(q)} · ranked by quality = |rho| × (1 − H)",
            chip=("FULL SAMPLE", "warning"),
            label_col="Variable",
            sign_color_cols=set(),
            col_precision={"Rho PE": 2, "Rho EY": 2, "Entropy": 2,
                           "Coverage": 0, "Quality": 3, f"Dev rho +{_DEV_H}D": 2},
            max_height=520,
            footer=("Rho PE, entropy and quality use the whole sheet; the engine's own weights "
                    "are walk-forward, so they differ. "
                    f"Dev rho: the column against NIFTY's next {_DEV_H} sessions, on the rows "
                    "before the holdout only."
                    + (" Earnings Yield is 100/PE, so correlations with it are these with the "
                       "sign turned." if mirrored else "")),
        )

    # ── 3 · DETAIL ────────────────────────────────────────────────────────
    if not excluded:
        return
    render_section_header(
        "Excluded Columns",
        "Numeric columns in the sheet the engine will not take, and the rule each one fails.",
        icon="file-text",
        accent="violet",
    )
    render_table_panel(
        pd.DataFrame([{"Column": c, "Reason": _why_excluded(raw_df, c)} for c in excluded])
        .sort_values(["Reason", "Column"]).reset_index(drop=True),
        key="dr-excluded", label_col="Column",
        context=f"{len(excluded)} columns", max_height=340,
    )
