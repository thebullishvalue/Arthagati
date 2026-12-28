"""The verdict: one direction, a fixed set of horizons, random markets for chance, and PE to beat."""

import numpy as np
import pandas as pd
import pytest

import chance
import precedent as prec
import random_market
import validation as val
from random_market import RandomMarkets

N = 5200


@pytest.fixture(scope="module")
def market():
    """A NIFTY whose returns follow a known, slow signal."""
    rng = np.random.default_rng(11)
    signal = np.zeros(N)
    for i in range(1, N):
        signal[i] = 0.98 * signal[i - 1] + rng.normal()
    nifty = 10_000 * np.exp(np.cumsum(0.0006 * np.r_[0, signal[:-1]] + rng.normal(0, 0.004, N)))
    return signal, nifty, rng.normal(size=N).cumsum()


def markets_for(score, nifty, pe, k=200):
    """Random markets for a score that does not read the price: only the price is redrawn."""
    tile = lambda a: np.tile(a, (k, 1))
    return RandomMarkets(nifty=random_market.simulate_prices(nifty, k), pe=tile(pe), mood=tile(score))


def verdict(score, nifty, baseline=None):
    frame = pd.DataFrame({"DATE": pd.bdate_range("2005-01-03", periods=N), "Mood_Score": score, "NIFTY": nifty})
    pe = np.zeros(N) if baseline is None else -baseline
    return val.validate(frame, chance.measure(frame, markets_for(score, nifty, pe)), baseline=baseline)


def test_an_inverted_score_has_no_edge(market):
    signal, nifty, _ = market
    assert verdict(signal, nifty).verdict == val.VERDICT_UNCOMPARED
    inverted = verdict(-signal, nifty)
    assert inverted.rho < 0
    assert inverted.verdict == val.VERDICT_NO_EDGE


def test_the_verdict_depends_on_the_baseline(market):
    signal, nifty, noise = market
    blurred = signal + np.random.default_rng(5).normal(0, 4, N)
    above = verdict(signal, nifty, noise)
    assert above.verdict == val.VERDICT_ABOVE and above.margin_p <= 0.05
    below = verdict(blurred, nifty, signal)
    assert below.verdict == val.VERDICT_BELOW and below.margin < 0
    assert verdict(signal, nifty, signal).verdict == val.VERDICT_LEVEL


def test_cheap_is_good_earns_nothing_on_a_random_walk():
    """The fault this null replaced: minus the price ranks a random walk's returns well, and knows nothing."""
    rng = np.random.default_rng(21)
    ps = []
    for i in range(20):
        nifty = 10_000 * np.exp(np.cumsum(rng.normal(3e-4, 0.01, N)))
        sims = random_market.simulate_prices(nifty, 200, seed=i)
        frame = pd.DataFrame({"DATE": pd.bdate_range("2005-01-03", periods=N), "Mood_Score": -nifty, "NIFTY": nifty})
        r = val.validate(frame, chance.measure(frame, RandomMarkets(nifty=sims, pe=sims, mood=-sims)))
        assert r.holdout_chance > 0.3 and r.chance_rho < r.holdout_chance / 2
        ps.append(r.p_value)
    assert 0.25 < np.mean(ps) < 0.75 and np.mean(np.array(ps) <= 0.05) <= 0.25


def test_market_rows_score_as_the_single_series_does(market):
    signal, nifty, _ = market
    window = slice(N - 1300, N)
    rows = val.score_window_rows(np.stack([signal, -signal]), np.stack([nifty, nifty]), window, (20, 60))
    one = val.score_window(signal, nifty, window, (20, 60))[0]
    assert rows == pytest.approx([one, -one])


def test_band_order_is_tested_against_random_markets(market):
    signal, nifty, _ = market
    score = np.clip(signal * 6, -100, 100)
    frame = pd.DataFrame({"DATE": pd.bdate_range("2005-01-03", periods=N), "Mood_Score": score, "NIFTY": nifty})
    held = prec.build(frame, chance.measure(frame, markets_for(score, nifty, np.ones(N))))
    assert held.verdict == prec.VERDICT_HELD and held.n_markets == 200
    turned = prec.build(frame.assign(Mood_Score=-score), chance.measure(frame, markets_for(-score, nifty, np.ones(N))))
    assert turned.verdict == prec.VERDICT_NOT_HELD


def test_a_picked_set_cannot_pass_cleanly(market):
    signal, nifty, noise = market
    frame = pd.DataFrame({"DATE": pd.bdate_range("2005-01-03", periods=N), "Mood_Score": np.clip(signal * 6, -100, 100), "NIFTY": nifty})
    c = chance.measure(frame, markets_for(frame["Mood_Score"].to_numpy(), nifty, np.ones(N)))
    assert val.validate(frame, c, baseline=noise, picked=True).verdict == val.VERDICT_PICKED
    assert prec.build(frame, c, picked=True).verdict == prec.VERDICT_PICKED


def test_a_longer_sheet_does_not_add_horizons():
    assert val.verdict_horizons(700) == [20, 60]
    assert val.verdict_horizons(1250) == [20, 60, 125]
    assert val.verdict_horizons(100_000) == [20, 60, 125]
