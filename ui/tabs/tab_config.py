"""
Arthagati — Configuration: what the engine is running on.

The predictor set is the engine's only structural input; every other
hyperparameter is fixed in config.py and is not tunable from the interface.

Eight presets, each carrying a recorded holdout rho, a margin over the −PE
baseline and a p-value, is a comparison table — so it is one. It lived in the
sidebar, where a 260px column had to carry a four-row statistics block, a
blurb, a missing-columns warning and a multiselect, which made the most
consequential control in the product the hardest thing on screen to read. The
rail keeps the quick-switch; this page carries the evidence.

Reading order:

  1 SCAN     what is running?          Active Model
  2 SIGNAL   what else could run?      Profile Comparison
  3 STATE    what exactly is on?       Active Columns
  4 DETAIL   why is a column missing?  Eligibility Rules
"""

from __future__ import annotations

import pandas as pd
import streamlit as st
from streamlit.components.v1 import html as _components_html

import validation as val
from config import PREDICTOR_PROFILES, PROFILE_MEASUREMENT_CONTEXT
from ui import format as fmt
from ui.components import (
    render_empty_state,
    render_kpi_strip,
    render_note,
    render_section_header,
    render_table_panel,
)


def _preset_frame(available: list[str], resolve, current: str) -> pd.DataFrame:
    base = PROFILE_MEASUREMENT_CONTEXT["baseline_rho"]
    rows = []
    for key, spec in PREDICTOR_PROFILES.items():
        present, missing = resolve(key, available)
        m = spec["measured"]
        rows.append({
            "Profile": spec["label"],
            "Columns": len(present),
            "Missing": len(missing),
            "Dev rho": float(m["dev_rho"]),
            "Dev p": float(m["dev_p"]),
            "Holdout rho": float(m["holdout_rho"]),
            "By chance": float(m["chance_rho"]),
            "p": float(m["p_value"]),
            "vs −PE": float(m["holdout_rho"]) - float(base),
            "Selected": "Yes" if key == current else "No",
        })
    return pd.DataFrame(rows)


#: Scrolls the column picker into view, retrying for up to 4 s while
#: Streamlit mounts it. Same parent-document reach as the rail's popover guard.
_SCROLL_TO_PICKER_HTML = (
    "<script>(function(){var n=0,t=setInterval(function(){n++;try{"
    "var el=window.parent.document.querySelector("
    "'[data-testid=\"stMain\"] [data-testid=\"stMultiSelect\"]');"
    "if(el){clearInterval(t);el.scrollIntoView({behavior:'smooth',block:'center'});}"
    "else if(n>40){clearInterval(t);}}catch(e){clearInterval(t);}},100);})();</script>"
)


def _custom_picker(available: list[str], on_change) -> None:
    """Hand-picked set. Staged, then applied.

    The multiselect fires on every checkbox and each change would otherwise
    trigger a full engine recompute, so the commit is explicit. The preset
    dropdown applies immediately because it is one discrete choice.
    """
    staged = st.multiselect(
        "Predictor columns", options=available,
        default=list(st.session_state["active_predictors"]),
        help="NIFTY-derived columns are withheld — using one would make the "
             "valuation score a function of the price it is scored against.")
    if not staged:
        render_note("Select at least one predictor. The active set is unchanged "
                    "until a valid selection is applied.")
        return

    staged_set = set(staged)
    active_set = set(st.session_state["active_predictors"])
    changed = staged_set != active_set
    if changed:
        added, removed = staged_set - active_set, active_set - staged_set
        parts = ([f"+{len(added)}"] if added else []) + ([f"−{len(removed)}"] if removed else [])
        render_note(f"Pending: {' · '.join(parts)} — {len(staged)} columns after apply.")

    if st.button("Apply configuration" if changed else "No changes",
                 width="stretch", disabled=not changed,
                 type="primary" if changed else "secondary") and changed:
        on_change(tuple(staged))


def render(*, available_predictors, resolve_profile, detect_profile, profile_applies, shown_profile,
           on_profile_change, on_predictors_change) -> None:
    active = tuple(st.session_state.get("active_predictors", ()))
    detected = detect_profile(active, available_predictors)
    # Set when Custom was picked in the rail; read once, on this render only.
    scroll_to_picker = st.session_state.pop("_scroll_to_picker", False)
    ctx = PROFILE_MEASUREMENT_CONTEXT

    # ── 1 · SCAN ──────────────────────────────────────────────────────────
    render_section_header(
        "Active Model",
        "The predictor set is the engine's only structural input. Everything else — "
        "half-lives, band edges, Kalman parameters, the Anumaan cone — is fixed "
        "and deliberately not tunable from the interface.",
        icon="cpu",
    )
    render_kpi_strip([
        {"label": "Active set", "value": str(len(active)),
         "subtext": "columns feeding the engine", "color_class": "accent", "icon": "cpu"},
        {"label": "Eligible", "value": str(len(available_predictors)),
         "subtext": "pass coverage and uniqueness", "color_class": "neutral",
         "icon": "database"},
        {"label": "Profile",
         "value": PREDICTOR_PROFILES.get(detected, {}).get("label", "Custom"),
         "subtext": "matched exactly against this sheet", "color_class": "neutral",
         "icon": "layers"},
        {"label": "−PE alone, recorded", "value": fmt.rho(ctx["baseline_rho"]),
         "subtext": f"holdout rho on {ctx['measured_date']}, no engine",
         "color_class": "neutral", "icon": "zap"},
    ], max_cols=4)

    # ── 2 · SIGNAL ────────────────────────────────────────────────────────
    render_section_header(
        "Profile Comparison",
        "What each preset scored when it was last measured. Choose on the development columns: "
        "choosing on the holdout would make it part of the choice, and it could no longer test "
        "it. Validation re-measures the active set on today's sheet.",
        icon="target",
        accent="cyan",
    )
    render_table_panel(
        _preset_frame(available_predictors, resolve_profile, detected),
        key="cfg-presets", label_col="Profile",
        context=f"Recorded {ctx['measured_date']} · {ctx['rows']:,} rows "
                f"({ctx['span']}) · holdout {ctx['holdout']}",
        chip=("HISTORICAL RECORD", "warning"),
        sign_color_cols={"vs −PE"},
        col_precision={"Dev rho": 3, "Dev p": 2, "Holdout rho": 3, "By chance": 3, "vs −PE": 3, "p": 2,
                       "Columns": 0, "Missing": 0},
        max_height=380,
        footer=f"By chance: the holdout rho the same preset averages in {ctx['markets']:,} markets nothing predicts, "
               "drawn from NIFTY's own daily returns. p: the share of them that did at least as well; under "
               f"{val.GATE_MAX_P_VALUE:g} is an edge. The development p flatters Measured, which was chosen on those rows.",
    )

    left, right = st.columns([5, 7], gap="small")
    with left:
        render_section_header("Profile Selection", "Applies immediately and recomputes.",
                              icon="settings")
        keys = list(PREDICTOR_PROFILES) + ["custom"]
        labels = {k: PREDICTOR_PROFILES[k]["label"] for k in PREDICTOR_PROFILES}
        labels["custom"] = "Custom"
        # Opened at the same choice the rail shows, Custom included, so a
        # Custom picked in the rail arrives here with its picker open.
        shown = shown_profile(active, available_predictors)
        chosen = st.selectbox(
            "Predictor profile", options=keys,
            index=keys.index(shown) if shown in keys else len(keys) - 1,
            format_func=lambda k: (
                labels[k] if k == "custom"
                else labels[k] + (f" · {n} cols" if (n := len(resolve_profile(k, available_predictors)[0])) else "")),
            label_visibility="collapsed")
        if chosen != "custom":
            preds, missing = resolve_profile(chosen, available_predictors)
            render_note(PREDICTOR_PROFILES[chosen]["blurb"])
            if missing:
                render_note(
                    f"<strong>{len(missing)} column{'' if len(missing) == 1 else 's'} not in this sheet</strong> — "
                    f"{', '.join(missing[:6])}{'…' if len(missing) > 6 else ''}. The "
                    "preset applies without them, so its recorded measurement no "
                    "longer describes the set you would be running.")
            if profile_applies(chosen, preds) and chosen != shown:
                on_profile_change(chosen, tuple(preds))
        else:
            if shown != "custom":
                # Record the choice and rerun, so the rail says Custom too.
                st.session_state["predictor_profile"] = "custom"
                st.rerun()
            _custom_picker(available_predictors, on_predictors_change)
            # Arrived from the rail: the picker sits below the fold.
            if scroll_to_picker:
                _components_html(_SCROLL_TO_PICKER_HTML, height=0)

    # ── 3 · STATE ─────────────────────────────────────────────────────────
    with right:
        render_section_header(
            "Active Columns",
            f"{len(active)} columns currently feeding the correlation layer.",
            icon="grid", accent="emerald")
        if not active:
            render_empty_state(
                "No predictors, by design",
                "The score reads PE and Earnings Yield alone. Pick another profile, or Custom, to add columns.",
                eyebrow="PE Only")
        else:
            render_table_panel(
                pd.DataFrame([
                    {"Column": c,
                     "Status": "Eligible" if c in available_predictors else "Missing"}
                    for c in sorted(active)]),
                key="cfg-active", label_col="Column",
                context="Sorted alphabetically", max_height=340)

    # ── 4 · DETAIL ────────────────────────────────────────────────────────
    render_section_header(
        "Eligibility Rules",
        "Why a column present in the sheet may not appear in the universe. Applied "
        "in load order, before any profile resolves.",
        icon="file-text",
        accent="violet",
    )
    render_table_panel(
        pd.DataFrame([
            {"Rule": "Anchor or index key",
             "Effect": "Excluded — the score is measured against it"},
            {"Rule": "Computed from NIFTY's price history",
             "Effect": "Excluded — its edge would be partly price predicting itself"},
            {"Rule": "Duplicate of a derived column",
             "Effect": "Excluded — the loader derives it already"},
            {"Rule": "Coverage below threshold",
             "Effect": "Excluded — too few real values to estimate a correlation from"},
            {"Rule": "Too few unique values",
             "Effect": "Excluded — a near-constant column carries no rank information"},
        ]),
        key="cfg-rules", label_col="Rule", max_height=260, context="In the order they are applied",
    )
