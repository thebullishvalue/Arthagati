"""
Arthagati — Configuration: what the engine is running on.

The predictor set is the engine's only structural input; every other
hyperparameter is fixed in config.py and is not tunable from the interface.

Nine presets, each carrying a recorded rho, a margin over PE
alone and a p-value, is a comparison table — so it is one. It lived in the
sidebar, where a 260px column had to carry a four-row statistics block, a
blurb, a missing-columns warning and a multiselect, which made the most
consequential control in the product the hardest thing on screen to read. The
rail keeps the quick-switch; this page carries the evidence.

Reading order:

  1 SCAN     what is running?          Active Model
  2 SIGNAL   what else could run?      Profile Comparison
  3 STATE    what exactly is on?       Active Columns
  4 DETAIL   why is a column missing?  Which Columns Can Be Chosen
"""

from __future__ import annotations

import pandas as pd
import streamlit as st
from streamlit.components.v1 import html as _components_html

import validation as val
from config import (
    PREDICTOR_MIN_COVERAGE,
    PREDICTOR_MIN_UNIQUE,
    PREDICTOR_PROFILES,
    PROFILE_MEASUREMENT_CONTEXT,
)
from ui import format as fmt
from ui.components import (
    panel,
    render_empty_state,
    render_interpretation_card,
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
            "Rho": float(m["rho"]),
            "By chance": float(m["chance_rho"]),
            "p": float(m["p_value"]),
            "Lead over PE": float(m["rho"]) - float(base),
            "Holdout rho": float(m["holdout_rho"]),
            "Holdout p": float(m["holdout_p"]),
            "In use": "Yes" if key == current else "No",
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
        help="What the engine reads beside PE and Earnings Yield. Columns made from NIFTY's own price are not offered: "
             "the score would be partly the price it is tested against. Nothing changes until you apply it.")
    if not staged:
        render_note("Choose at least one column. For none at all, choose the PE Only profile.")
        return

    staged_set = set(staged)
    active_set = set(st.session_state["active_predictors"])
    changed = staged_set != active_set
    if changed:
        added, removed = staged_set - active_set, active_set - staged_set
        parts = ([f"{len(added)} added"] if added else []) + ([f"{len(removed)} taken out"] if removed else [])
        render_note(f"Not applied yet: {' and '.join(parts)}, {len(staged)} in all.")

    if st.button("Apply these columns" if changed else "No change to apply",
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
        "The columns the engine reads are the one thing to choose. Everything else, such as half-lives, band "
        "edges and the Anumaan cone, is fixed.",
        icon="cpu",
    )
    render_kpi_strip([
        {"label": "Active", "value": str(len(active)),
         "subtext": "columns the engine reads beside PE", "color_class": "accent", "icon": "cpu"},
        {"label": "Eligible", "value": str(len(available_predictors)),
         "subtext": "columns you can choose", "color_class": "neutral",
         "icon": "database"},
        {"label": "Profile",
         "value": PREDICTOR_PROFILES.get(detected, {}).get("label", "Custom"),
         "subtext": "the one these columns belong to", "color_class": "neutral",
         "icon": "layers"},
        {"label": "PE alone", "value": fmt.rho(ctx["baseline_rho"]),
         "subtext": f"its rho with no engine, measured {ctx['measured_date']}",
         "color_class": "neutral", "icon": "zap"},
    ], max_cols=4)

    # ── 2 · SIGNAL ────────────────────────────────────────────────────────
    render_section_header(
        "Profile Comparison",
        "What each profile scored when it was last measured, on every scored day. Validation measures "
        "the active columns on today's sheet.",
        icon="target",
        accent="cyan",
    )
    render_table_panel(
        _preset_frame(available_predictors, resolve_profile, detected),
        key="cfg-presets", label_col="Profile",
        context=f"Measured {ctx['measured_date']} · {ctx['rows']:,} rows "
                f"({ctx['span']}) · holdout {ctx['holdout']}",
        chip=("RECORDED", "warning"),
        sign_color_cols={"Lead over PE"},
        col_precision={"Rho": 3, "Holdout rho": 3, "Holdout p": 3, "By chance": 3, "Lead over PE": 3, "p": 3,
                       "Columns": 0, "Missing": 0},
        max_height=380,
        footer=f"Rho: how well the score put NIFTY's next returns in order, averaged over {ctx['validated_on']}. By chance: what the same "
               f"profile averages in {ctx['markets']:,} random markets. p: the share of them that did at least as well; under {val.GATE_MAX_P_VALUE:g} is "
               "an edge for a set chosen beforehand. The lowest p of nine does not pass that way, and Measured's columns were picked on "
               "the rows before the holdout, so its p flatters it.",
    )

    left, right = st.columns([5, 7], gap="small")
    with left:
        render_section_header("Choose a Profile", "A profile applies at once, and the engine runs again.",
                              icon="settings")
        with panel("form-cfg", "Profile"), st.container(key="formbody-cfg"):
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
                    else labels[k] + (f" · {n} column{'' if n == 1 else 's'}" if (n := len(resolve_profile(k, available_predictors)[0])) else "")),
                label_visibility="collapsed")
            if chosen != "custom":
                preds, missing = resolve_profile(chosen, available_predictors)
                render_note(PREDICTOR_PROFILES[chosen]["blurb"])
                if missing:
                    render_note(
                        f"<strong>{len(missing)} column{' is' if len(missing) == 1 else 's are'} not in this sheet</strong>: "
                        f"{', '.join(missing)}. The profile runs without {'it' if len(missing) == 1 else 'them'}, so its "
                        "record is not that of the columns in use.")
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
            "What the engine reads beside PE and Earnings Yield.",
            icon="grid", accent="emerald")
        if not active:
            render_empty_state(
                "None, by choice",
                "The score reads PE and Earnings Yield alone. Choose another profile, or Custom, to add columns.",
                eyebrow="PE Only")
        else:
            render_table_panel(
                pd.DataFrame([
                    {"Column": c,
                     "Status": "Eligible" if c in available_predictors else "Missing"}
                    for c in sorted(active)]),
                key="cfg-active", label_col="Column",
                context=f"{len(active)} column{'' if len(active) == 1 else 's'}, in order of name", max_height=340)

    # ── 4 · DETAIL ────────────────────────────────────────────────────────
    render_section_header(
        "Which Columns Can Be Chosen",
        "Why a column of the sheet may not be offered. Drivers lists the ones left out.",
        icon="file-text",
        accent="violet",
    )
    render_interpretation_card("Left out, in this order", "<br>".join(f"<strong>{what}</strong>: {why}." for what, why in (
        ("The date, NIFTY, PE and Earnings Yield", "the score is built on these, or tested against them"),
        ("Computed from NIFTY's price, or from PE", "what it showed would be partly the price predicting itself"),
        ("A repeat of a spread the app works out itself", "the same thing would count twice"),
        (f"Figures on fewer than {PREDICTOR_MIN_COVERAGE:.0f}% of days", "too little to compare; a zero counts as no figure"),
        (f"Fewer than {PREDICTOR_MIN_UNIQUE} different values", "a column that hardly changes puts nothing in order"))))
