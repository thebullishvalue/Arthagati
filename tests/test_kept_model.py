"""The model's columns come back after a refresh, as codes, and only on a sheet that has them all."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ui import theme  # noqa: E402

SHEET = ["DATE", "NIFTY", "PE", "IN_YC (10-2)", "VIX"]


@pytest.fixture
def browser(monkeypatch):
    jar = {}

    def refresh():
        opened = dict(jar)
        monkeypatch.setattr(theme.st, "session_state", {})
        monkeypatch.setattr(theme, "kept_choice", lambda n: opened.get(n, ""))
    monkeypatch.setattr(theme, "keep_choice", jar.__setitem__)
    refresh()
    return jar, refresh


def test_the_columns_come_back_and_are_not_written_by_name(browser):
    jar, refresh = browser
    chosen = ["PE", "DATE", None, "IN_YC (10-2)"]
    theme.keep_columns("m", chosen)
    assert "PE" not in jar["m"]
    refresh()
    theme.keep_columns("m", None)              # a new session has chosen nothing yet
    assert theme.kept_columns("m", SHEET) == chosen


def test_a_sheet_without_one_of_them_gives_nothing(browser):
    theme.keep_columns("m", ["PE", "VIX"])
    assert theme.kept_columns("m", SHEET[:-1]) is None


def test_starting_over_forgets_them(browser):
    _, refresh = browser
    theme.keep_columns("m", ["PE"])
    theme.keep_columns("m", [])
    theme.keep_columns("m", None)
    assert theme.kept_columns("m", SHEET) is None
    refresh()
    theme.keep_columns("m", None)
    assert theme.kept_columns("m", SHEET) is None
