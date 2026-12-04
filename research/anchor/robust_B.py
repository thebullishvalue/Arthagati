import sys; sys.path.insert(0, "../basket")
from common import *
from scipy.stats import norm
A, C, raw = setup()
E = eligible(raw, C); n = len(raw); W0 = 252; HS = n - int(round(n * 0.25))
F = {h: fwd(raw.NIFTY.to_numpy(float), h) for h in H_ALL}
pe, ey, _ = A.splice_pe_breaks(raw)
anc = np.clip(-30 * norm.ppf(np.clip(A.adaptive_percentile(pe, half_life=1260), 0.001, 0.999)), -100, 100); anc[:W0] = np.nan
S = {"PE anchor alone": anc}
for k in C.PREDICTOR_PROFILES:
    m = A._calculate_historical_mood_impl(raw, list(A.resolve_profile(k, E)[0]))["Mood_Score"].to_numpy().copy(); m[:W0] = np.nan; S[k] = m
yrs = raw.DATE.dt.year.to_numpy()
YB = [(max(int(np.where(yrs == y)[0][0]), W0), int(np.where(yrs == y)[0][-1]) + 1) for y in range(2007, 2027)]
for HV, label in (((20, 60, 125), "app's validated horizons 20/60/125"), ((20, 60), "20/60 (Study B)")):
    dparts = [(off, nb) for off in range(0, 200, 25) for nb in (4, 6, 8, 10)]
    hparts = [(HS + off, nb) for off in range(0, 125, 20) for nb in (4, 6, 8)]
    Ad = np.array([score(anc, F, a, HS, nb=nb)[0] for a, nb in dparts]); Ah = np.array([score(anc, F, a, n, HV, nb=nb)[0] for a, nb in hparts])
    Ay = {h: np.array([rho(anc[a:b], F[h][a:b]) for a, b in YB]) for h in (60, 125)}
    print(f"\n── {label}: profile minus PE anchor alone ──  (anchor: dev {Ad.mean():.3f}, holdout {Ah.mean():.3f})")
    print(f"{'profile':12s} {'holdout':>8s} {'won':>6s}  {'dev':>7s} {'won':>6s}  {'yr60 won':>9s} {'t':>6s}  {'yr125 won':>9s} {'t':>6s}")
    for k, s in S.items():
        if k == "PE anchor alone": continue
        hh = np.array([score(s, F, a, n, HV, nb=nb)[0] for a, nb in hparts]) - Ah
        dd = np.array([score(s, F, a, HS, nb=nb)[0] for a, nb in dparts]) - Ad
        out = f"{k:12s} {hh.mean():+8.3f} {(hh>0).sum():>3d}/{len(hh)}  {dd.mean():+7.3f} {(dd>0).sum():>3d}/{len(dd)}"
        for h in (60, 125):
            yy = np.array([rho(s[a:b], F[h][a:b]) for a, b in YB]) - Ay[h]; yy = yy[np.isfinite(yy)]
            out += f"  {(yy>0).sum():>5d}/{len(yy)} {yy.mean()/(yy.std(ddof=1)/np.sqrt(len(yy))):+6.2f}"
        print(out)
