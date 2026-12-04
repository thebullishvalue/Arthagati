import sys; sys.path.insert(0, "../basket")
from common import *
from scipy.stats import norm
A = load_app()
d = pickle.load(open("../basket/pre.pkl", "rb")); raw = d["raw"]; n = len(raw); W0 = 252; HS = n - int(round(n * 0.25))
F = {h: fwd(raw.NIFTY.to_numpy(float), h) for h in H_ALL}
V = pickle.load(open("display.pkl", "rb")); new = V["hl1260 probit×30 spliced"]; old = V["app today (Measured, OU)"]
unspl = V["hl1260 probit×30"]; i = int(raw.index[raw.DATE == pd.Timestamp("2021-03-31")][0])
print("splice leaves every pre-break score unchanged:", bool(np.allclose(new[:i], unspl[:i])), "| max diff after:", round(float(np.max(np.abs(new[i:] - unspl[i:]))), 1))
def report(s, inner, outer, label):
    c = np.select([s < -outer, s < -inner, s <= inner, s <= outer], [0, 1, 2, 3], 4)
    out = f"{label:34s}"
    for j, nm in enumerate(["V.Bear", "Bear", "Neut", "Bull", "V.Bull"]):
        m = (c[W0:] == j); f250 = F[250][W0:][m]; f60 = F[60][W0:][m]
        out += f" | {nm} {100*m.mean():4.1f}% {100*np.nanmean(f60):+5.1f}/{100*np.nanmean(f250):+5.1f}" if m.sum() else f" | {nm}   —"
    print(out)
print("share of days · mean forward 60D / 250D return, full history after warm-up")
report(old, 20, 45, "app today, bands 20/45")
report(new, 20, 45, "new, bands 20/45 (z 0.67/1.5)")
report(new, 30, 60, "new, bands 30/60 (z 1/2)")
report(new, 20, 60, "new, bands 20/60 (z 0.67/2)")
report(new, 30, 70, "new, bands 30/70 (z 1/2.33)")
ep = {"2008-01-08 pre-GFC peak": "2008-01-08", "2009-03-09 GFC low": "2009-03-09", "2010-11-05 peak": "2010-11-05",
      "2011-12-20 low": "2011-12-20", "2015-03-03 peak": "2015-03-03", "2016-02-29 low": "2016-02-29",
      "2020-01-17 pre-COVID": "2020-01-17", "2020-03-23 COVID low": "2020-03-23", "2021-10-18 peak": "2021-10-18",
      "2022-06-17 low": "2022-06-17", "2024-09-26 peak": "2024-09-26", "2025-03-03 low": "2025-03-03", "today": str(raw.DATE.iloc[-1].date())}
print(f"\n{'episode':26s} {'NIFTY':>8s} {'PE':>6s} {'app today':>10s} {'new':>7s}  250D after")
for k, dt in ep.items():
    j = int(np.searchsorted(raw.DATE.values, np.datetime64(dt)))
    print(f"{k:26s} {raw.NIFTY.iloc[j]:8.0f} {raw.NIFTY50_PE.iloc[j]:6.1f} {old[j]:+10.1f} {new[j]:+7.1f}  {('' if np.isnan(F[250][j]) else f'{100*F[250][j]:+.0f}%')}")
