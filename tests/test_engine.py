"""The engine: no reading depends on anything after it, and the same sheet gives the same score."""

import pandas as pd
import pytest


@pytest.mark.parametrize("cut", [520, 700, 899])
def test_no_series_looks_ahead(run, sheet, mood, cut):
    """Cut the sheet at a past date: every column must read as it does with the later rows present."""
    pd.testing.assert_frame_equal(run(sheet.head(cut)), mood.head(cut), check_exact=False, atol=1e-9, rtol=0)


def test_future_values_do_not_move_the_past(run, sheet, mood):
    changed = sheet.copy()
    numeric = changed.columns.drop("DATE")
    changed.loc[700:, numeric] = changed.loc[700:, numeric] * 1.7
    pd.testing.assert_frame_equal(run(changed).head(700), mood.head(700), check_exact=False, atol=1e-9, rtol=0)


def test_deterministic(run, sheet, mood):
    pd.testing.assert_frame_equal(run(sheet), mood)


def test_regime_cards_agree_with_the_label(mood):
    known = mood[mood["Regime"] != "Unknown"]
    assert len(known)
    persistent = known["Hurst_Level"] > known["Hurst_Median"]
    assert (persistent == known["Regime"].isin(["Trending", "Volatile Trend"])).all()
    ordered = known["Entropy_Level"] < known["Entropy_Median"]
    assert (ordered == known["Regime"].isin(["Trending", "Mean-Reverting"])).all()
