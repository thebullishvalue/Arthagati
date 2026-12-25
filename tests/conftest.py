"""A small synthetic sheet, and the app's modules importable without a browser."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["ARTHAGATI_SHEET_ID"] = "test-sheet-id"
os.environ["ARTHAGATI_SHEET_GID"] = "0"
logging.disable(logging.WARNING)      # Streamlit's "missing ScriptRunContext"

PREDICTORS = ["SPREAD_02Y", "US_TERM_SPREAD", "CRR", "US02Y"]


def make_sheet(n: int = 900, seed: int = 3) -> pd.DataFrame:
    """A sheet as the app receives it: text dates, rates that wander, PE that reverts."""
    rng = np.random.default_rng(seed)

    def ar(phi, sd, mean):
        x = np.zeros(n)
        for i in range(1, n):
            x[i] = phi * x[i - 1] + rng.normal(0, sd)
        return mean + x

    pe = ar(0.99, 0.25, 21.0)
    earnings = 800 * np.exp(np.linspace(0, 0.5, n))
    us02, us10, in02 = ar(0.995, 0.04, 3.0), ar(0.995, 0.04, 3.4), ar(0.995, 0.04, 6.5)
    return pd.DataFrame({
        "DATE": [f"{d.day}/{d:%m/%Y}" for d in pd.bdate_range("2015-01-01", periods=n)],
        "NIFTY": pe * earnings, "NIFTY50_PE": pe,
        "US02Y": us02, "US10Y": us10, "IN02Y": in02, "IN10Y": in02 + 0.6,
        "SPREAD_02Y": in02 - us02, "CRR": ar(0.995, 0.03, 4.5),
        "AD_RATIO": np.exp(rng.normal(0, 0.4, n)),
    })


@pytest.fixture(scope="session")
def app():
    import arthagati
    return arthagati


@pytest.fixture(scope="session")
def sheet() -> pd.DataFrame:
    return make_sheet()


@pytest.fixture(scope="session")
def run(app):
    """CSV frame in, the full engine frame out, as a page would see it."""
    def _run(frame: pd.DataFrame) -> pd.DataFrame:
        with app.quiet_engine_logs():
            m = app._calculate_historical_mood_impl(app.parse_sheet(frame.to_csv(index=False)), PREDICTORS)
        wt = app._calculate_wavetrend_impl(m)
        m["WT1"], m["WT2"] = wt["wt1"].to_numpy(), wt["wt2"].to_numpy()
        an = app.anumaan_engine.run(m["Mood_Score"].to_numpy(float))
        return m.assign(**{f"AN_{c}": an[c].to_numpy() for c in an.columns})
    return _run


@pytest.fixture(scope="session")
def mood(run, sheet) -> pd.DataFrame:
    return run(sheet)
