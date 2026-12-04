"""Research harness: load the sheet through the app's own loader, and a fast
replica of the mood engine (layers 1-4) built from per-variable pieces that do
not depend on which other predictors are in the set."""
import sys, os, warnings, pickle, time
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
# Two settings, both from the environment (see research/README.md):
#   ARTHAGATI_LOCAL_CSV  the sheet, exported as CSV. Required; never committed.
#   ARTHAGATI_REPO       the app checkout whose engine the scripts load.
#                        Defaults to this checkout. Most scripts need v2.13.4.
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.environ.get("ARTHAGATI_REPO") or os.path.join(HERE, "..", ".."))
CSV = os.environ.get("ARTHAGATI_LOCAL_CSV", "")
sys.path.insert(0, REPO)
os.environ["ARTHAGATI_SHEET_ID"] = "x"; os.environ["ARTHAGATI_SHEET_GID"] = "y"

def load_app():
    import requests
    if not CSV or not os.path.isfile(CSV):
        raise SystemExit("Set ARTHAGATI_LOCAL_CSV to a CSV export of the sheet.")
    class R:
        def __init__(s, t): s.text = t
        def raise_for_status(s): pass
    _csv = open(CSV).read()
    requests.get = lambda *a, **k: R(_csv)
    import importlib.util, logging
    logging.disable(logging.CRITICAL)
    spec = importlib.util.spec_from_file_location("arth", os.path.join(REPO, "arthagati.py"))
    A = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(A)
    except BaseException:
        pass
    return A

def eligible(raw, C):
    return [c for c in raw.columns
            if c not in C.NON_PREDICTOR_COLS and c not in C.CIRCULAR_COLUMNS
            and c not in C.DUPLICATE_COLUMNS and pd.api.types.is_numeric_dtype(raw[c])
            and float((raw[c].notna() & (raw[c] != 0)).mean() * 100) >= C.PREDICTOR_MIN_COVERAGE
            and raw[c].nunique() >= C.PREDICTOR_MIN_UNIQUE]

def precompute(A, C, raw, vars_):
    """Everything per variable: percentile series, checkpoint corr with PE/EY, entropy."""
    n = len(raw)
    pct_hl = min(C.PCT_HALF_LIFE, n // 2)
    pe = raw["NIFTY50_PE"].values; ey = raw["NIFTY50_EY"].values
    min_warmup = min(C.CORR_MIN_WARMUP, n // 2)
    rebal = max(min(C.CORR_REBALANCE_PERIOD, max((n - min_warmup) // 3, 1)), 1)
    cps = list(range(min_warmup, n, rebal))
    if cps[-1] != n - 1:
        cps.append(n - 1)
    out = dict(n=n, cps=cps, min_warmup=min_warmup,
               pe_pct=A.adaptive_percentile(pe, half_life=pct_hl),
               ey_pct=A.adaptive_percentile(ey, half_life=pct_hl), var={})
    for v in vars_:
        vals = raw[v].values
        rets = np.r_[np.nan, np.diff(vals)]; rets = np.where(np.isfinite(rets), rets, np.nan)
        pcs, ecs, ents = [], [], []
        for k, cp in enumerate(cps):
            cp_n = (cps[k - 1] + 1) if k > 0 else (cps[0] + 1)
            hl = min(C.CORR_HALF_LIFE, cp_n // 2) if cp_n > 20 else max(cp_n // 2, 5)
            w = A.exponential_decay_weights(cp_n, hl)
            r = rets[1:cp_n]; r = r[np.isfinite(r)]
            ents.append(A.shannon_entropy(r) if len(r) > 10 else 0.5)
            a = A.weighted_spearman(pe[:cp_n], vals[:cp_n], w)
            b = A.weighted_spearman(ey[:cp_n], vals[:cp_n], w)
            pcs.append(a if np.isfinite(a) else 0.0); ecs.append(b if np.isfinite(b) else 0.0)
        out["var"][v] = dict(pct=A.adaptive_percentile(vals, half_life=pct_hl),
                             pc=np.array(pcs), ec=np.array(ecs), ent=np.array(ents))
    return out

BLEND = 1.0 - np.exp(-np.log(2) / 2.0)

def raw_mood(P, vars_, mode="engine", anchor_w=0.5):
    """Layers 1-3. mode 'engine' replicates the app; 'anchor' has no predictors."""
    n, cps = P["n"], P["cps"]
    pe_base = 1.0 - 2.0 * P["pe_pct"]; ey_base = 2.0 * P["ey_pct"] - 1.0
    if mode == "anchor" or not vars_:
        return 0.5 * np.clip(0.5 * pe_base, -1, 1) + 0.5 * np.clip(0.5 * ey_base, -1, 1)
    pe_adj = np.zeros(n); ey_adj = np.zeros(n); pe_s = np.zeros(n); ey_s = np.zeros(n)
    prev_pw = prev_ew = prev_pc = prev_ec = None
    for k, cp in enumerate(cps):
        s0 = cps[k - 1] + 1 if k > 0 else 0; s1 = cp + 1
        pr = {v: abs(P["var"][v]["pc"][k]) * max(1 - P["var"][v]["ent"][k], 0.1) for v in vars_}
        er = {v: abs(P["var"][v]["ec"][k]) * max(1 - P["var"][v]["ent"][k], 0.1) for v in vars_}
        pt = max(sum(pr.values()), 1e-10); et = max(sum(er.values()), 1e-10)
        pw = {v: pr[v] / pt for v in vars_}; ew = {v: er[v] / et for v in vars_}
        pc = {v: P["var"][v]["pc"][k] for v in vars_}; ec = {v: P["var"][v]["ec"][k] for v in vars_}
        if prev_pw is not None:
            pw = {v: BLEND * pw[v] + (1 - BLEND) * prev_pw[v] for v in vars_}
            ew = {v: BLEND * ew[v] + (1 - BLEND) * prev_ew[v] for v in vars_}
            pc = {v: BLEND * pc[v] + (1 - BLEND) * prev_pc[v] for v in vars_}
            ec = {v: BLEND * ec[v] + (1 - BLEND) * prev_ec[v] for v in vars_}
        prev_pw, prev_ew, prev_pc, prev_ec = pw, ew, pc, ec
        pe_s[s0:s1] = sum(abs(pc[v]) for v in vars_); ey_s[s0:s1] = sum(abs(ec[v]) for v in vars_)
        sp = np.zeros(s1 - s0); se = np.zeros(s1 - s0)
        for v in vars_:
            vp = P["var"][v]["pct"][s0:s1]
            sp += (1.0 if pc[v] >= 0 else -1.0) * pw[v] * (1.0 - 2.0 * vp)
            se += (1.0 if ec[v] >= 0 else -1.0) * ew[v] * (2.0 * vp - 1.0)
        pe_adj[s0:s1] = sp; ey_adj[s0:s1] = se
    pes = np.clip(anchor_w * pe_base + (1 - anchor_w) * pe_adj, -1, 1)
    eys = np.clip(anchor_w * ey_base + (1 - anchor_w) * ey_adj, -1, 1)
    tot = pe_s + ey_s; tot = np.where(tot > 0, tot, 1.0)
    return (pe_s / tot) * pes + (ey_s / tot) * eys

def ou_scale(raw, scale=30.0):
    """Layer 4, verbatim."""
    n = len(raw); counts = np.arange(1, n + 1)
    cs = np.cumsum(raw); m = cs / counts
    v = (np.cumsum(raw ** 2) - cs ** 2 / counts) / np.maximum(counts - 1, 1)
    sd = np.maximum(np.sqrt(np.maximum(v, 0)), 1e-6); sd[0] = 1.0
    r = (raw - m) / sd
    th = np.full(n, 0.05); mu = np.zeros(n); sg = np.ones(n)
    x, y = r[:-1], r[1:]; npt = np.arange(1, n)
    sx, sy, sx2, sxy = np.cumsum(x), np.cumsum(y), np.cumsum(x * x), np.cumsum(x * y)
    vx = sx2 - sx ** 2 / npt; cxy = sxy - sx * sy / npt
    bh = cxy / np.where(vx < 1e-12, 1e-12, vx)
    b = np.clip(bh + (1 + 3 * bh) / np.maximum(npt, 1), 1e-6, 1 - 1e-6)
    a = sy / npt - b * sx / npt
    t = np.clip(-np.log(b), 1e-4, 10.0); mu_ = a / (1 - b)
    ve = np.maximum(np.cumsum((y - a - b * x) ** 2) / npt, 0)
    s2 = np.where((1 - b ** 2) > 1e-12, 2 * t * ve / np.maximum(1 - b ** 2, 1e-12), ve)
    ok = npt >= 50
    th[1:][ok] = t[ok]; mu[1:][ok] = mu_[ok]; sg[1:][ok] = np.sqrt(np.maximum(s2, 1e-12))[ok]
    ts = np.maximum(sg / np.sqrt(2 * np.maximum(th, 1e-4)), 1e-6)
    return np.clip((r - mu) / ts * scale, -100, 100)

def mood(P, vars_, **kw):
    s = ou_scale(raw_mood(P, vars_, **kw))
    s[: P["min_warmup"]] = np.nan
    return s

# ── scoring, as validation.py does it ──────────────────────────────────────
from scipy.stats import rankdata
H_ALL = (20, 60, 125, 250); H_VAL = (20, 60)

def fwd(nifty, h):
    o = np.full(len(nifty), np.nan); o[:-h] = nifty[h:] / nifty[:-h] - 1; return o

def rho(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 60: return np.nan
    a, b = rankdata(x[ok]), rankdata(y[ok])
    return float(np.corrcoef(a, b)[0, 1])

def blocks(start, stop, nb=6):
    total = stop - start; size = max(60, total // nb); out, pos = [], start
    while pos < stop and len(out) < nb:
        end = stop if len(out) == nb - 1 else min(pos + size, stop)
        if end - pos >= 60: out.append((pos, end))
        pos = end
    return out

def score(sig, F, s0, s1, hs=H_ALL, nb=6):
    per = {h: [] for h in hs}
    for a, b in blocks(s0, s1, nb):
        for h in hs:
            r = rho(sig[a:b], F[h][a:b])
            if np.isfinite(r): per[h].append(r)
    allr = [r for v in per.values() for r in v]
    return (float(np.mean(allr)) if allr else np.nan), {h: (float(np.mean(v)) if v else np.nan) for h, v in per.items()}

def setup():
    A = load_app(); import config as C
    raw = A.load_data()
    return A, C, raw
