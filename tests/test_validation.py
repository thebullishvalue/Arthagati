"""The verdict: one direction, a fixed set of horizons, and PE to beat as well as chance."""

import numpy as np
import pandas as pd
import pytest

import validation as val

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


def verdict(score, nifty, baseline=None):
    frame = pd.DataFrame({"DATE": pd.bdate_range("2005-01-03", periods=N), "Mood_Score": score, "NIFTY": nifty})
    return val.validate(frame, baseline=baseline, n_permutations=100)


def test_an_inverted_score_has_no_edge(market):
    signal, nifty, _ = market
    assert verdict(signal, nifty).verdict == val.VERDICT_UNCOMPARED
    inverted = verdict(-signal, nifty)
    assert inverted.holdout_rho < -val.GATE_MIN_RHO
    assert inverted.verdict == val.VERDICT_NO_EDGE


def test_the_verdict_depends_on_the_baseline(market):
    signal, nifty, noise = market
    blurred = signal + np.random.default_rng(5).normal(0, 4, N)
    above = verdict(signal, nifty, noise)
    assert above.verdict == val.VERDICT_ABOVE and above.margin_p <= 0.05
    below = verdict(blurred, nifty, signal)
    assert below.verdict == val.VERDICT_BELOW and below.margin < 0
    assert verdict(signal, nifty, signal).verdict == val.VERDICT_LEVEL


def test_a_longer_sheet_does_not_add_horizons():
    assert val.verdict_horizons(700) == [20, 60]
    assert val.verdict_horizons(1250) == [20, 60, 125]
    assert val.verdict_horizons(100_000) == [20, 60, 125]
