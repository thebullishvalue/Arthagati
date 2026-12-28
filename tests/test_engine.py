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


def test_the_half_life_is_the_one_the_score_has(app):
    """A score that keeps half its distance over 80 sessions, with daily noise on top, reads about 80."""
    rng = np.random.default_rng(2)
    keep, x = 0.5 ** (1 / 80), np.zeros(20_000)
    for i in range(1, len(x)):
        x[i] = keep * x[i - 1] + rng.normal()
    score = 5 + 3 * (x + rng.normal(0, 2, len(x)))
    half_life, centre = app.reversion_fit(score, np.arange(len(x)) >= 252)
    # The noise is lost in full at once, so some of the distance goes with it: a little under 80.
    assert 60 < half_life[-1] < 95 and abs(centre[-1] - score.mean()) < 3
    assert np.isnan(half_life[:252 + app.REVERSION_LAG + app.REVERSION_MIN_PAIRS - 1]).all()


def test_us_rates_are_used_a_session_late(app, sheet):
    df = app.parse_sheet(sheet.to_csv(index=False))
    late = app.known_at_close(df)
    assert (late["US02Y"].iloc[1:].to_numpy() == df["US02Y"].iloc[:-1].to_numpy()).all()
    ok = late.iloc[1:]
    assert np.allclose(ok["SPREAD_02Y"], ok["IN02Y"] - ok["US02Y"]) and np.allclose(ok["US_TERM_SPREAD"], ok["US10Y"] - ok["US02Y"])
    pd.testing.assert_frame_equal(late[["DATE", "NIFTY", "NIFTY50_PE", "IN02Y"]], df[["DATE", "NIFTY", "NIFTY50_PE", "IN02Y"]])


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
