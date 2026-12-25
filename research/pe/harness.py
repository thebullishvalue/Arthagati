"""Load the app's engine (ARTHAGATI_REPO) as a module, fed from the CSV at ARTHAGATI_LOCAL_CSV."""
import os, sys, io, warnings, logging
warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
ROOT = os.environ["ARTHAGATI_REPO"]
CSV = os.environ.get("ARTHAGATI_LOCAL_CSV")
os.environ.setdefault("ARTHAGATI_SHEET_ID", "local")
os.environ.setdefault("ARTHAGATI_SHEET_GID", "0")
import requests
class _R:
    def __init__(self, t): self.text = t
    def raise_for_status(self): pass
_TEXT = {"csv": open(CSV).read() if CSV else ""}
def _get(url, *a, **k):
    if "docs.google.com" in str(url):
        if _TEXT.get("fail"):
            raise requests.exceptions.ConnectionError("simulated outage")
        return _R(_TEXT["csv"])
    raise RuntimeError("no network in audit")
requests.get = _get
sys.path.insert(0, ROOT)
import contextlib
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    import arthagati as A
import numpy as np, pandas as pd
from config import DEPENDENT_VARS

def load(text=None):
    if text is not None:
        _TEXT["csv"] = text
    A.load_data.clear()
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return A.load_data()

def engine(raw, preds=None):
    preds = list(preds or DEPENDENT_VARS)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        m = A._calculate_historical_mood_impl(raw, preds)
        wt = A._calculate_wavetrend_impl(m)
        m["WT1"], m["WT2"] = wt["wt1"].values, wt["wt2"].values
        an = A.anumaan_engine.run(m["Mood_Score"].to_numpy(float))
        for c in an.columns:
            m["AN_" + c] = an[c].to_numpy()
    return m
