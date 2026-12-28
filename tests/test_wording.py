"""2.26.0: every line stands in a box, and the page says what the code does."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

import config
import precedent as prec
from ui import format as fmt

ROOT = Path(__file__).resolve().parents[1]
FILES = [ROOT / "arthagati.py", ROOT / "config.py", ROOT / "ui/components.py", ROOT / "ui/anumaan_pane.py",
         *sorted((ROOT / "ui/tabs").glob("tab_*.py"))]


@pytest.fixture(scope="module")
def clean(app, sheet):
    return app.parse_sheet(sheet.to_csv(index=False))


def said(path: Path) -> list[str]:
    """Every string in the code that is not a docstring, an f-string's fixed parts included."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    docs = {id(n.body[0].value) for n in ast.walk(tree)
            if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and n.body
            and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
    return [n.value for n in ast.walk(tree)
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs]


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_no_code_or_short_form_reaches_the_page(path):
    """"+60D" read as calendar days, "−PE" as a sum, and Keep and Useful as advice."""
    banned = re.compile(r"\+\d+D\b|−PE|\bDev rho|\bIndep\.|\bbase rate|\bvs\b|anumaan\.pine")
    found = [s for s in said(path) if banned.search(s)]
    assert not found, found


def test_the_scan_can_fail(tmp_path):
    bad = tmp_path / "x.py"
    bad.write_text('"""+60D in a docstring is not shown."""\nx = 3\ny = f"rho at +60D is {x}"\n', encoding="utf-8")
    assert [s for s in said(bad) if "+60D" in s] == ["rho at +60D is "]


def test_a_note_is_drawn_only_inside_a_panel():
    """render_note on the bare page is a loose line: every call stands in the two forms' panels."""
    where = {p.name: p.read_text(encoding="utf-8").count("render_note(") for p in FILES if "tabs" in str(p)}
    assert {k for k, v in where.items() if v} == {"tab_config.py"}
    text = (ROOT / "ui/tabs/tab_config.py").read_text(encoding="utf-8")
    assert text.index("render_note(PREDICTOR") > text.index('panel("form-cfg"') and '_custom_picker(available_predictors' in text[text.index('panel("form-cfg"'):]


def test_horizons_in_words():
    assert fmt.horizons([20]) == "20 sessions" and fmt.horizons([20, 60]) == "20 and 60 sessions"
    assert fmt.horizons([20, 60, 125]) == "20, 60 and 125 sessions" and fmt.horizons([]) == ""
    assert config.PROFILE_MEASUREMENT_CONTEXT["validated_on"] == fmt.horizons(__import__("validation").VERDICT_HORIZONS)


def test_a_rounded_nothing_has_no_minus_sign():
    assert fmt.num(-0.04, 1, signed=True) == "+0.0" and fmt.num(-0.0, 1) == "0.0" and fmt.num(-0.06, 1) == "−0.1"


def test_the_box_and_the_badge_call_the_same_data_stale():
    for behind in range(0, 15):
        assert fmt.age_label(behind)[0].startswith("STALE") == (behind > fmt.STALE_AFTER)
    code = (ROOT / "arthagati.py").read_text(encoding="utf-8")
    assert "if behind > fmt.STALE_AFTER" in code and "fmt.age_label(behind)" in code


def test_what_a_profile_says_of_its_record_is_so():
    P = config.PREDICTOR_PROFILES
    rho = {k: v["measured"]["rho"] for k, v in P.items()}
    assert "lowest of the nine" in P["breadth"]["blurb"] and min(rho, key=rho.get) == "breadth" and len(P) == 9
    assert P["measured"]["blurb"].startswith("Four ") and len(P["measured"]["predictors"]) == 4
    assert set(P["measured"]["predictors"]) - set(P["rates"]["predictors"])       # so "some that Measured left out", not all it kept


def test_the_rules_shown_are_the_rules_applied(clean):
    import arthagati as app
    df = clean.copy()
    n = len(df)
    df["THIN"] = np.where(np.arange(n) < n * (config.PREDICTOR_MIN_COVERAGE / 100 - 0.02), np.arange(n) + 1.0, np.nan)
    df["FEW"] = (np.arange(n) % (config.PREDICTOR_MIN_UNIQUE - 1)) + 1.0
    df["GOOD"] = np.arange(n) + 1.0
    got = app.eligible_predictors(df)
    assert "GOOD" in got and "THIN" not in got and "FEW" not in got


# ── the pages, drawn ─────────────────────────────────────────────────────────
def _page(which: str, days: int, chance: str):
    import streamlit as st
    from tests_wording_data import market

    import arthagati as app
    raw, mood = market(days)
    ask = lambda: None
    if which == "analogs":
        from ui.tabs.tab_analogs import render
        render(mood, None, ask, chance == "picked")
    elif which == "validation":
        from ui.tabs.tab_validation import render
        render(mood, raw, None, ask, chance == "picked")
    elif which == "mood":
        from ui.tabs.tab_mood import render
        st.session_state["tf_selected"] = chance
        render(mood, timeframes=app.TIMEFRAMES, ou_proj_sessions=60)
    elif which == "drivers":
        from ui.tabs.tab_drivers import render
        render(raw, active_preds=(), available_predictors=app.eligible_predictors(raw),
               calculate_anchor_correlations=app.calculate_anchor_correlations)


@pytest.fixture
def data(monkeypatch, clean):
    """The conftest's sheet, scored, at any length."""
    import sys
    import types

    import arthagati as app
    mod = types.ModuleType("tests_wording_data")

    def market(days):
        raw = clean.iloc[:days].reset_index(drop=True)
        with app.quiet_engine_logs():
            mood = app.calculate_historical_mood(raw, dependent_vars=())
        w = app.calculate_wavetrend(mood)
        mood["WT1"], mood["WT2"] = w["wt1"].values, w["wt2"].values
        an = app.calculate_anumaan(mood)
        for c in an.columns:
            mood[f"AN_{c}"] = an[c].to_numpy()
        return raw, mood
    mod.market = market
    monkeypatch.setitem(sys.modules, "tests_wording_data", mod)
    return market


@pytest.mark.parametrize("which,days,how", [
    ("analogs", 200, "no"), ("analogs", 262, "no"), ("analogs", 420, "no"), ("analogs", 880, "no"), ("analogs", 880, "picked"),
    ("validation", 200, "no"), ("validation", 300, "no"), ("validation", 880, "no"),
    ("mood", 40, "1M"), ("mood", 300, "1M"), ("mood", 880, "MAX"), ("drivers", 880, "")])
def test_every_page_is_drawn_to_its_last_box(data, which, days, how):
    at = AppTest.from_function(_page, args=(which, days, how), default_timeout=60).run()
    assert not at.exception, at.exception
    text = " ".join(m.value for m in at.markdown)
    assert not re.search(r"\bnan\b|\bNone\b(?! of)|\binf\b", re.sub(r"<[^>]*>", " ", text)), re.findall(r".{40}\b(?:nan|None(?! of)|inf)\b.{20}", text)[:3]


def test_the_log_says_when_it_is_cut_short(data):
    from ui.tabs.tab_mood import _signal_log, _with_turns
    _, mood = data(880)
    m = _with_turns(mood)
    assert int((m["WT_Turn"] != 0).sum()) > len(_signal_log(m)) == 14


def test_every_band_fell_because_the_market_did_is_checked():
    code = (ROOT / "ui/tabs/tab_analogs.py").read_text(encoding="utf-8")
    assert 'ha["mean"] < da["mean"]' in code
    assert prec.BANDS == ("Bearish", "Neutral", "Bullish")
