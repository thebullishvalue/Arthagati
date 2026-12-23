"""The DATE, NIFTY and NIFTY50_PE columns of the sheet, row-aligned with engine_main.pkl, for a08 and a10."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "basket"))
from common import *
A, C, raw = setup()
full = pd.read_pickle("engine_main.pkl").reset_index(drop=True)
pe = raw[["DATE", "NIFTY", "NIFTY50_PE"]].reset_index(drop=True)
assert len(pe) == len(full) and (pd.to_datetime(pe.DATE).values == pd.to_datetime(full.DATE).values).all(), "rows differ"
pe.to_pickle("pe.pkl")
print("pe.pkl", pe.shape, pe.DATE.iloc[0], "→", pe.DATE.iloc[-1])
