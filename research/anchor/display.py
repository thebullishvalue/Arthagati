import sys; sys.path.insert(0, "../basket")
from common import *
from scipy.stats import norm
A = load_app()
d = pickle.load(open("../basket/pre.pkl", "rb")); P0, raw = d["P"], d["raw"]
n = len(raw); W0 = 252; HS = n - int(round(n * 0.25))
nifty = raw.NIFTY.to_numpy(float); pe_raw = raw.NIFTY50_PE.to_numpy(float)
i = int(raw.index[raw.DATE == pd.Timestamp("2021-03-31")][0])
pe_spl = pe_raw.copy(); pe_spl[:i] *= (pe_raw[i] / pe_raw[i - 1]) / (nifty[i] / nifty[i - 1])
app_cur = ou_scale(raw_mood(P0, ["SPREAD_02Y", "US_TERM_SPREAD", "CRR", "US02Y"]))   # what the app shows today (Measured)
anc_cur = ou_scale(raw_mood(P0, [], mode="anchor"))
def probit(pe, hl, k=30.0):
    p = np.clip(A.adaptive_percentile(pe, half_life=hl), 0.001, 0.999); return np.clip(-k * norm.ppf(p), -100, 100)
def linear(pe, hl):
    return 100.0 * (1 - 2 * A.adaptive_percentile(pe, half_life=hl))
V = {"app today (Measured, OU)": app_cur, "PE-only, current engine": anc_cur,
     "hl1260 probit×30": probit(pe_raw, 1260), "hl1260 probit×30 spliced": probit(pe_spl, 1260),
     "exp probit×30 spliced": probit(pe_spl, 10**7), "hl1260 linear spliced": linear(pe_spl, 1260)}
def bands(s):
    s = s[W0:]; return [round(100 * x, 1) for x in ((s > 45).mean(), ((s > 20) & (s <= 45)).mean(), ((s >= -20) & (s <= 20)).mean(), ((s < -20) & (s >= -45)).mean(), (s < -45).mean())]
print(f"{'variant':28s} {'V.Bull':>6s} {'Bull':>5s} {'Neut':>5s} {'Bear':>5s} {'V.Bear':>6s}  p1..p99        holdout mean  today")
for k, s in V.items():
    b = bands(s); q = np.percentile(s[W0:], [1, 99])
    print(f"{k:28s} {b[0]:6.1f} {b[1]:5.1f} {b[2]:5.1f} {b[3]:5.1f} {b[4]:6.1f}  {q[0]:+5.0f}..{q[1]:+4.0f}   {s[HS:].mean():+6.1f}      {s[-1]:+6.1f}")
pickle.dump(V, open("display.pkl", "wb"))
