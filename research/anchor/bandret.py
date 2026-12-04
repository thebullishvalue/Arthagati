import sys; sys.path.insert(0, "../basket")
from common import *
d = pickle.load(open("../basket/pre.pkl", "rb")); raw = d["raw"]; n = len(raw); W0 = 252; HS = n - int(round(n * 0.25))
F = {h: fwd(raw.NIFTY.to_numpy(float), h) for h in H_ALL}
V = pickle.load(open("display.pkl", "rb"))
names = ["V.Bear", "Bear", "Neutral", "Bull", "V.Bull"]
def cls(s): return np.select([s < -45, s < -20, s <= 20, s <= 45], [0, 1, 2, 3], 4)
for k in ("app today (Measured, OU)", "PE-only, current engine", "hl1260 probit×30 spliced", "exp probit×30 spliced"):
    s = V[k]; c = cls(s)
    for lab, (a, b) in (("full", (W0, n)), ("holdout", (HS, n))):
        line = f"{k:26s} {lab:8s}"
        for h in (60, 250):
            vals = []
            for j in range(5):
                m = (c[a:b] == j) & np.isfinite(F[h][a:b])
                vals.append(f"{100 * np.mean(F[h][a:b][m]):+5.1f}%({m.sum():4d})" if m.sum() >= 20 else "     —      ")
            line += f" | {h}D: " + " ".join(vals)
        print(line)
print("columns: " + " ".join(names) + "  (mean forward NIFTY return, rows)")
