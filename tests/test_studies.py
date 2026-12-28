"""WaveTrend's crossovers and Anumaan's widths: read off the whole history, and leaning with the band."""

import numpy as np

from core import anumaan
from precedent import band_index
from ui import signals as sig
from ui.market_days import next_sessions
from ui.tabs import tab_mood


def test_a_window_shows_every_crossover_in_it(mood):
    down, up = sig.wt_crossovers(mood["WT1"].to_numpy(), mood["WT2"].to_numpy())
    last = mood.iloc[-22:]
    marked = tab_mood._with_turns(mood)
    assert set(np.flatnonzero(marked["WT_Turn"])) == {*down, *up}
    tail = marked.loc[last.index[0]:]
    assert len(tab_mood._signal_log(tail, limit=99)) == sum(i >= last.index[0] for i in (*down, *up))
    assert len(tab_mood._signal_log(marked, limit=999)) == len(down) + len(up)


def test_the_cone_leans_with_the_band():
    """A score that drifts home from both sides: without the band the misses pile up on the side it drifts to."""
    rng = np.random.default_rng(1)
    x = np.zeros(6000)
    for i in range(1, len(x)):
        x[i] = 0.97 * x[i - 1] + rng.normal(0, 7)
    bands = band_index(x)
    made_in = np.r_[np.full(10, -1), bands[:-10]]

    def lean(run):
        s = run["settled"].to_numpy() & (made_in == 2)
        return run["mD"][s].mean() - run["mU"][s].mean()
    assert lean(anumaan.run(x)) > 0.12
    assert abs(lean(anumaan.run(x, states=bands))) < 0.08


def test_the_path_lands_on_trading_days():
    days = next_sessions("2026-12-24", 3)
    assert [str(d) for d in days] == ["2026-12-28", "2026-12-29", "2026-12-30"]
