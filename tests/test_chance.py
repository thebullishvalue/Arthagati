"""The chance results the app ships: found for a profile, refused for anything else, and never run by opening a page."""

import numpy as np
import pandas as pd
import pytest

import chance
import precedent as prec
import random_market
import validation as val
from config import PREDICTOR_PROFILES

N = 5200


@pytest.fixture(scope="module")
def frame():
    rng = np.random.default_rng(4)
    score = np.zeros(N)
    for i in range(1, N):
        score[i] = 0.98 * score[i - 1] + rng.normal()
    nifty = 10_000 * np.exp(np.cumsum(0.0006 * np.r_[0, score[:-1]] + rng.normal(0, 0.004, N)))
    return pd.DataFrame({"DATE": pd.bdate_range("2005-01-03", periods=N),
                         "Mood_Score": np.clip(score * 6, -100, 100), "NIFTY": nifty})


@pytest.fixture(scope="module")
def measured(frame):
    prices = random_market.simulate_prices(frame["NIFTY"].to_numpy(), 120)
    row = np.tile(frame["Mood_Score"].to_numpy(), (120, 1))
    return chance.measure(frame, random_market.RandomMarkets(nifty=prices, pe=prices, mood=row))


def test_every_profile_ships_with_its_results():
    meta, sets = chance._store(chance.STORE)
    # Broad is every eligible column, so its list is the sheet's and not the config's.
    fixed = [p for p in PREDICTOR_PROFILES.values() if p["predictors"] is not None]
    assert len(sets) == len(PREDICTOR_PROFILES) and {chance.key(p["predictors"]) for p in fixed} <= set(sets)
    assert all(c.n_markets == random_market.N_MARKETS == len(c.rho) for c in sets.values())
    for p in fixed:
        c, m = sets[chance.key(p["predictors"])], p["measured"]
        assert c.rho.mean() == pytest.approx(m["chance_rho"], abs=2e-3)
        assert random_market.share_as_high(m["rho"], c.rho)[0] == pytest.approx(m["p_value"], abs=2e-3)
        assert random_market.share_as_high(m["holdout_rho"], c.hold)[0] == pytest.approx(m["holdout_p"], abs=2e-3)


def test_stored_results_give_the_same_reports(frame, measured, tmp_path):
    path = tmp_path / "c.npz"
    chance.save(frame["DATE"].iloc[0], N, {chance.key(["B", "A"]): measured}, path)
    back = chance.shipped(frame, ["A", "B"], path)
    for report in (val.validate, prec.build):
        a, b = report(frame, measured), report(frame, back)
        assert a.verdict == b.verdict and a.p_value == b.p_value and a.n_markets == b.n_markets
    # Another set, another sheet, or a year's more rows: none.
    assert chance.shipped(frame, ["A"], path) is None
    assert chance.shipped(frame.iloc[1:], ["A", "B"], path) is None
    assert chance.shipped(frame.iloc[:-chance.MAX_ROW_DRIFT - 1], ["A", "B"], path) is None
    assert chance.shipped(frame.iloc[:-60], ["A", "B"], path) is not None


def test_without_results_nothing_is_called_an_edge(frame):
    v, p = val.validate(frame, None), prec.build(frame, None)
    assert v.verdict == val.VERDICT_UNTESTED and p.verdict == prec.VERDICT_UNTESTED
    assert np.isnan(v.p_value) and np.isnan(p.p_value) and v.n_markets == p.n_markets == 0
    turned = frame.assign(Mood_Score=-frame["Mood_Score"])
    assert val.validate(turned, None).verdict == val.VERDICT_NO_EDGE
    assert prec.build(turned, None).verdict == prec.VERDICT_NOT_HELD
