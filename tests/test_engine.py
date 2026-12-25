"""The engine: no reading depends on anything after it, and the same sheet gives the same score."""

import numpy as np
import pandas as pd
import pytest

import random_market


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


@pytest.mark.parametrize("columns", [[], ["SPREAD_02Y", "CRR", "LATE", "NIFTY50_PB", "NIFTY50_DY"]])
def test_the_random_markets_are_scored_by_the_engine(app, sheet, columns):
    """The batch is a second statement of the engine's arithmetic. It must not drift from the first."""
    df = app.parse_sheet(sheet.to_csv(index=False))
    df["LATE"] = df["US10Y"].where(np.arange(len(df)) >= 380)          # a column that starts after the warm-up
    df["NIFTY50_PB"], df["NIFTY50_DY"] = df["NIFTY"] / 4000, 15_000 / df["NIFTY"]
    nifty = df["NIFTY"].to_numpy()
    prices = random_market.simulate_prices(nifty, 3)
    batch = app._score_random_markets_impl(df, columns, prices)
    for row, price in zip(batch, prices):
        move = price / nifty
        one = df.assign(NIFTY=price, NIFTY50_PE=df["NIFTY50_PE"] * move, NIFTY50_PB=df["NIFTY50_PB"] * move,
                        NIFTY50_DY=df["NIFTY50_DY"] / move)
        one["NIFTY50_EY"] = 100.0 / one["NIFTY50_PE"]
        with app.quiet_engine_logs():
            score = app._calculate_historical_mood_impl(one, columns)["Mood_Score"].to_numpy()
        assert np.abs(score - row).max() < 1e-3


def test_the_pe_profile_is_a_score_and_a_named_profile(app, sheet):
    df = app.parse_sheet(sheet.to_csv(index=False))
    with app.quiet_engine_logs():
        mood = app._calculate_historical_mood_impl(df, [])["Mood_Score"].to_numpy()
    assert mood.std() > 5 and pd.Series(mood).corr(-df["NIFTY50_PE"], method="spearman") > 0.3
    available = ["SPREAD_02Y", "CRR"]
    assert app.resolve_profile("pe", available) == ([], []) and app.detect_profile((), available) == "pe"
    assert app.DEFAULT_PROFILE == "pe" and app.default_predictors(available) == ()
    # A preset whose columns are all absent has failed to resolve; it is not the PE profile.
    assert app.profile_applies("pe", []) and not app.profile_applies("minimal", [])
