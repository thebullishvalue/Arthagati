"""Shared pieces for the analog study: the engine frame, a fast replica of find_similar_periods that takes any
feature set and weights, forward returns, and scoring."""
import os, sys, pickle, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "basket"))
import numpy as np, pandas as pd
from scipy.stats import rankdata

TRAJ, SEP, TAIL, K = 20, 20, 90, 10
HS_DATE = pd.Timestamp("2021-10-26")       # validation.py's holdout start on this sheet

def load():
    full = pd.read_pickle("engine_main.pkl")
    return full.reset_index(drop=True)

def fwd(nifty, h):
    o = np.full(len(nifty), np.nan); o[:-h] = (nifty[h:] / nifty[:-h] - 1) * 100; return o

def detrended_windows(x, w=TRAJ):
    """Row p: x[p-w:p] detrended by least squares and scaled to unit norm (the matcher's candidate path).
    cur[p]: x[p-w+1:p+1], the same for the CURRENT day (the matcher includes today in its own path)."""
    n = len(x); t = np.arange(w, dtype=float); tm = t - t.mean(); tv = (tm ** 2).sum()
    def dt(seg):
        m = seg.mean(1, keepdims=True); s = ((seg - m) * tm).sum(1, keepdims=True) / tv
        r = seg - (m + s * tm); nr = np.linalg.norm(r, axis=1, keepdims=True)
        return np.where(nr < 1e-12, 0.0, r / np.where(nr < 1e-12, 1, nr))
    cand = np.zeros((n, w)); cur = np.zeros((n, w))
    idx = np.arange(w)[None, :]
    p = np.arange(w, n); cand[p] = dt(x[p[:, None] - w + idx])
    q = np.arange(w - 1, n); cur[q] = dt(x[q[:, None] - w + 1 + idx])
    return cand, cur

def ledoit_wolf(cov, n):
    p = cov.shape[0]; mu = np.trace(cov) / p
    delta = np.sum((cov - mu * np.eye(p)) ** 2) / p
    return cov, mu, delta

def match(t, F, ok, warm_end, days, cand, cur, A, w=(0.55, 0.35, 0.10), k=K, sep=SEP, tail=TAIL, maha_fn=None):
    """Positions of the k analogs the app would show on row t. F: feature matrix (rows x features) as the
    matcher builds it on row t (roc etc. already causal). ok: rows usable as candidates."""
    n = t + 1; tl = min(tail, max(n - 5, 1))
    pos = np.arange(warm_end, n - tl)
    if len(pos) < 5: return np.array([], int), None
    H = F[pos].copy()
    for c in range(H.shape[1]):
        v = np.isfinite(H[:, c]); med = np.median(H[v, c]) if v.any() else 0.0; H[~v, c] = med
    cv = np.where(np.isfinite(F[t]), F[t], 0.0)
    score = np.zeros(len(pos))
    if w[0]:
        cov = np.cov(H, rowvar=False)
        if cov.ndim < 2: cov = np.array([[max(float(cov), 1e-6)]])
        d = A.mahalanobis_distance_batch(H, cv, cov); mx = d.max() if d.max() > 0 else 1.0
        score += w[0] * (1 - d / mx)
    if w[1]:
        ts = np.where(pos >= TRAJ, (cand[pos] @ cur[t] + 1) / 2, 0.0)
        score += w[1] * ts
    if w[2]:
        score += w[2] * np.exp(-np.log(2) * (days[t] - days[pos]) / 365.0)
    score /= max(sum(w), 1e-9)
    order = np.argsort(-score, kind="stable"); chosen = []
    for j in order:
        p = pos[j]
        if all(abs(p - c) >= sep for c in chosen):
            chosen.append(p)
            if len(chosen) >= k: break
    return np.array(chosen, int), score

def app_features(full):
    roc = full["NIFTY"].pct_change(14).fillna(0).to_numpy()
    return np.column_stack([full.Mood_Score, full.Mood_Volatility, roc, full.Hurst, full.Market_Entropy]).astype(float)

def spearman(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 20: return np.nan
    return float(np.corrcoef(rankdata(x[ok]), rankdata(y[ok]))[0, 1])
