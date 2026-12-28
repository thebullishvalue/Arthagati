"""
Anumaan on the Mood Score — anumaan.pine's engine, adapted to a sentiment score.

anumaan.pine (thebullishvalue/Indicator, v2.8) asks of a price: how far can it
go in the next H bars, has that range held on this chart, and what are its
trend and its risk doing. Here the same questions are asked of the Mood Score,
bar for bar in the script's order, with Pine's semantics kept where they decide
a value (ta.ema seeded with its first value and skipping na, ta.percentrank
over the previous `length` values, comparisons with na false).

WHAT IS THE SAME
    The risk forecast's three horizons and weights (0.25 · 5-bar + 0.40 · 22-bar
    + 0.35 · 252-bar), its 252-bar warm-up, the 500-bar risk rank and its
    thirds, risk momentum over one horizon, the trend tape over 63 / 126 / 252
    bars, the four-rung stretch ladder (H/2, H, 2H, 4H), and the learned widths:
    every forecast made H bars ago is settled, a miss widens its band and a hit
    narrows it, so the miss rate converges on the target (adaptive conformal
    inference), with a term for the risk regime and a term for the trend state,
    each side separately. No distribution is assumed, which is what lets the
    engine move from prices to a score at all.

WHAT CHANGES, AND WHY
    · A move is a CHANGE IN POINTS, not a log return. The score is bounded at
      ±100 and crosses zero, so a log or a percentage of it means nothing.
      Every "return" below is m[t] − m[t−j]; the cone is m ± q · σ · √H.
    · Risk is the squared one-bar change. A score has no open, high or low,
      so Garman-Klass has nothing to read; the script's own fallback for a bar
      with no range is the squared return, and that is what every bar uses
      here. The script's rescale to close-to-close variance is then exactly 1.
    · The stops become TOUCH LEVELS: the low and the high the score should
      reach within H bars one time in five, settled on the lowest and highest
      score of those bars (the score has no intrabar range either). Nothing is
      held, so nothing is stopped out.
    · The widths also learn by the score's own band (``states``). A score far
      from its usual level tends back to it, which a price does not, so a cone
      learned without the band sat too high when the score was high: 17% of
      misses fell below it and 3% above, where 10% and 10% were asked.
    · Not carried over: the exposure dial and its proof (there is no position
      in a score), the ledger and the pull-back marks (each was measured on
      forward PRICE returns of stocks, a claim that does not transfer to a
      score), the volume profile and VWAP (no volume), and the midline (on a
      score it is the line itself, H bars late).

    The engine's calibration is not assumed to carry over either: it is
    measured here, on this series, by the same settling that sets the widths.
    The record it returns is that measurement.

Pure numpy — no Streamlit — so the research suite can import it.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

WARM = 252      # bars before the risk forecast's first reading
RN = 500        # the risk rank's look-back
NAN = float("nan")


# ── Pine built-ins ─────────────────────────────────────────────────────────────
def _ema(x: np.ndarray, n: int) -> np.ndarray:
    """ta.ema: alpha 2/(n+1), seeded with the first non-na value; na inputs skipped."""
    a = 2.0 / (n + 1.0)
    out = np.full(len(x), NAN)
    s = NAN
    for i, v in enumerate(x):
        if not math.isnan(v):
            s = v if math.isnan(s) else a * v + (1.0 - a) * s
        out[i] = s
    return out


def _percentrank(x: np.ndarray, n: int) -> np.ndarray:
    """ta.percentrank: share of the previous n values <= the current one; na anywhere gives na."""
    out = np.full(len(x), NAN)
    if len(x) > n:
        W = np.lib.stride_tricks.sliding_window_view(x, n + 1)
        with np.errstate(invalid="ignore"):
            p = (W[:, :-1] <= W[:, -1:]).sum(axis=1) / n * 100.0
        out[n:] = np.where(np.isnan(W).any(axis=1), NAN, p)
    return out


def _lag(x: np.ndarray, j: int) -> np.ndarray:
    if j <= 0:
        return x.copy()
    if j >= len(x):
        return np.full(len(x), NAN)
    return np.r_[np.full(j, NAN), x[:-j]]


def _sma_skip_na(x: np.ndarray, n: int) -> np.ndarray:
    """ta.sma with na inputs skipped: the mean of the last n non-na values (na until n are seen)."""
    out = np.full(len(x), NAN)
    buf: list[float] = []
    s = 0.0
    for i, v in enumerate(x):
        if not math.isnan(v):
            buf.append(v)
            s += v
            if len(buf) > n:
                s -= buf.pop(0)
        if len(buf) == n:
            out[i] = s / n
    return out


def _inv_norm(p: float) -> float:
    """Acklam's inverse normal, the script's f_invNorm. Used once, to start the widths."""
    def tail(q):
        return ((((((-7.784894002430293e-03 * q - 3.223964580411365e-01) * q - 2.400758277161838) * q
                   - 2.549732539343734) * q + 4.374664141464968) * q + 2.938163982698783) /
                ((((7.784695709041462e-03 * q + 3.224671290700398e-01) * q + 2.445134137142996) * q
                  + 3.754408661907416) * q + 1.0))
    if p < 0.02425:
        return tail(math.sqrt(-2.0 * math.log(p)))
    if p > 1.0 - 0.02425:
        return -tail(math.sqrt(-2.0 * math.log(1.0 - p)))
    q = p - 0.5
    r = q * q
    return ((((((-3.969683028665376e+01 * r + 2.209460984245205e+02) * r - 2.759285104469687e+02) * r
               + 1.383577518672690e+02) * r - 3.066479806614716e+01) * r + 2.506628277459239) * q /
            (((((-5.447609879822406e+01 * r + 1.615858368580409e+02) * r - 1.556989798598866e+02) * r
               + 6.680131188771972e+01) * r - 1.328068155288572e+01) * r + 1.0))


# ── the engine ─────────────────────────────────────────────────────────────────
def run(
    mood,
    H: int = 10,
    cover: float = 80.0,
    touch: float = 20.0,
    eta: float = 0.02,
    adapt_risk: bool = True,
    adapt_trend: bool = True,
    states=None,
) -> pd.DataFrame:
    """Every series the pane and the mood chart draw, one row per input row.

    mood: the Mood Score, oldest first. H: the horizon in bars. cover: the
    cone's coverage in percent. touch: the touch levels' probability in
    percent. eta, adapt_risk, adapt_trend: the script's learning speed and its
    two "Adapt cone to …" switches. states: a third term for the widths, 0, 1 or
    2 per row (the app gives the score's band); None leaves the script's two.

    The frame's ``attrs["record"]`` carries the calibration measured on the
    whole series (see ``record``).
    """
    m = np.asarray(mood, dtype=float)
    n = len(m)
    H = int(H)
    bi = np.arange(n)

    # ── 1 · THE RISK FORECAST ──────────────────────────────────────────────
    r1 = m - _lag(m, 1)
    vBar = r1 * r1                                  # no range: the script's own fallback, on every bar
    varS, varM, varL = _ema(vBar, 5), _ema(vBar, 22), _ema(vBar, 252)
    with np.errstate(invalid="ignore"):
        s0 = np.where(bi >= WARM, np.sqrt(0.25 * varS + 0.40 * varM + 0.35 * varL), NAN)
        sig = np.where(s0 > 0.0, s0, NAN)           # risk per bar, in mood points
    sH = sig * math.sqrt(H)                          # risk over the horizon

    prk = _percentrank(sig, RN)
    regOk = (bi >= WARM + RN) & ~np.isnan(prk)
    with np.errstate(invalid="ignore"):
        regRaw = np.where(regOk, np.where(prk < 100.0 / 3.0, 0, np.where(prk < 200.0 / 3.0, 1, 2)), 1).astype(int)
    reg = regRaw if adapt_risk else np.ones(n, dtype=int)

    with np.errstate(divide="ignore", invalid="ignore"):
        rMom = np.log(sig / _lag(sig, H))
        rmS = np.where(rMom > 0.10, 2, np.where(rMom < -0.10, 0, 1)).astype(int)
        T = ((m - _lag(m, 63)) / (sig * math.sqrt(63.0)) + (m - _lag(m, 126)) / (sig * math.sqrt(126.0))
             + (m - _lag(m, 252)) / (sig * math.sqrt(252.0))) / 3.0
        trRaw = np.where(T > 0.5, 2, np.where(T < -0.5, 0, 1)).astype(int)
    trs = trRaw if adapt_trend else np.ones(n, dtype=int)

    bs = np.ones(n, dtype=int) if states is None else np.asarray(states, dtype=int)
    by_state = 0.0 if states is None else 1.0

    # ── 2 · THE CONE, THE TOUCH LEVELS AND THE LADDER · LEARNED WIDTHS ─────
    # A width holds nine numbers in logs: [0..2] by risk regime, [3..5] by trend, [6..8] by state.
    aTail = (1.0 - cover / 100.0) / 2.0
    pTch = touch / 100.0
    zInit = math.log(_inv_norm(1.0 - aTail))
    sInit = math.log(_inv_norm(1.0 - pTch / 2.0))   # a Brownian path touches −b with probability 2·Φ(−b)

    def w_new(b0):
        return [b0, b0, b0] + [0.0] * 6

    def f_q(a, rg, tr, st):
        return math.exp(a[rg] + a[3 + tr] + a[6 + st])

    def f_step(a, rg, tr, st, e):
        a[rg] += e
        a[3 + tr] += e if adapt_trend else 0.0
        a[6 + st] += e * by_state

    RG = [max(2, H // 2), H, 2 * H, 4 * H]
    NR = len(RG)
    wU = [w_new(zInit) for _ in RG]
    wD = [w_new(zInit) for _ in RG]
    wS, wR = w_new(sInit), w_new(sInit)
    with np.errstate(divide="ignore", invalid="ignore"):
        U = [(m - _lag(m, j)) / (_lag(sig, j) * math.sqrt(j)) for j in RG]
        pS = (pd.Series(m).rolling(H, min_periods=1).min().to_numpy() - _lag(m, H)) / _lag(sH, H)
        pR = (pd.Series(m).rolling(H, min_periods=1).max().to_numpy() - _lag(m, H)) / _lag(sH, H)

    QU = np.full((NR, n), NAN)
    QD = np.full((NR, n), NAN)
    BU = np.full((NR, n), NAN)       # the band each rung is judged against: the one in force when its forecast was made
    BD = np.full((NR, n), NAN)
    OK = np.zeros((NR, n), dtype=bool)
    MU = np.zeros((NR, n), dtype=bool)
    MD = np.zeros((NR, n), dtype=bool)
    X = np.full((NR, n), NAN)
    qS = np.full(n, NAN)
    qR = np.full(n, NAN)
    mS = np.zeros(n, dtype=bool)
    mR = np.zeros(n, dtype=bool)

    for t in range(n):
        for i, j in enumerate(RG):
            uu = U[i][t]
            quP = QU[i][t - j] if t >= j else NAN
            qdP = QD[i][t - j] if t >= j else NAN
            BU[i][t], BD[i][t] = quP, qdP
            if not math.isnan(uu) and not math.isnan(quP):
                up, dn = uu > quP, uu < -qdP
                f_step(wU[i], reg[t - j], trs[t - j], bs[t - j], eta * ((1.0 if up else 0.0) - aTail))
                f_step(wD[i], reg[t - j], trs[t - j], bs[t - j], eta * ((1.0 if dn else 0.0) - aTail))
                OK[i][t], MU[i][t], MD[i][t] = True, up, dn
                X[i][t] = uu / quP if uu >= 0.0 else uu / qdP
            if not math.isnan(sig[t]):
                QU[i][t] = f_q(wU[i], reg[t], trs[t], bs[t])
                QD[i][t] = f_q(wD[i], reg[t], trs[t], bs[t])
        if OK[1][t]:                                  # the pane's own rung has settled: so have the touch levels
            mS[t] = pS[t] < -qS[t - H]                # na comparisons are false
            mR[t] = pR[t] > qR[t - H]
            f_step(wS, reg[t - H], trs[t - H], bs[t - H], eta * ((1.0 if mS[t] else 0.0) - pTch))
            f_step(wR, reg[t - H], trs[t - H], bs[t - H], eta * ((1.0 if mR[t] else 0.0) - pTch))
        if not math.isnan(sig[t]):
            qS[t] = f_q(wS, reg[t], trs[t], bs[t])
            qR[t] = f_q(wR, reg[t], trs[t], bs[t])

    settled = OK[1]
    ladOk = OK.all(axis=0)
    ladUp = MU.sum(axis=0)
    ladDn = MD.sum(axis=0)
    with np.errstate(invalid="ignore"):
        ladX = np.where(ladOk, X.mean(axis=0), NAN)
        ladN = np.where(ladX >= 0.0, ladUp, ladDn)
    miss = np.where(settled, (MU[1] | MD[1]).astype(float), NAN)
    covRecent = 1.0 - _sma_skip_na(miss, 250)

    # ── 4 · LEVELS, in mood points ─────────────────────────────────────────
    upper = m + QU[1] * sH
    lower = m - QD[1] * sH
    touchLo = m - qS * sH
    touchHi = m + qR * sH

    out = pd.DataFrame({
        "u": U[1], "bU": BU[1], "bD": BD[1], "mU": MU[1], "mD": MD[1], "settled": settled,
        "sig": sig, "sH": sH, "prk": prk, "regOk": regOk, "regRaw": regRaw, "rMom": rMom, "rmS": rmS,
        "T": T, "trRaw": trRaw,
        "ladOk": ladOk, "ladUp": ladUp, "ladDn": ladDn, "ladX": ladX, "ladN": ladN,
        "qU": QU[1], "qD": QD[1], "qS": qS, "qR": qR, "mS": mS, "mR": mR,
        "upper": upper, "lower": lower, "touchLo": touchLo, "touchHi": touchHi,
        # The landing band: the cone drawn H bars ago, at today's bar.
        "landUp": _lag(upper, H), "landDn": _lag(lower, H),
        "covRecent": covRecent,
    })
    out.attrs["H"] = H
    out.attrs["cover"] = cover
    out.attrs["touch"] = touch
    out.attrs["record"] = record(out)
    return out


def record(an: pd.DataFrame) -> dict:
    """The engine's calibration over the rows given: how often the cone held and
    how often each touch level was reached, against what was asked of them.

    Every row counts once its forecast has settled. A row's forecast settles H
    bars after it is made, so the record over a window is the record of the
    forecasts that landed in it.
    """
    s = an["settled"].to_numpy(dtype=bool)
    nF = int(s.sum())
    if nF == 0:
        return dict(n=0, cover=NAN, touch_lo=NAN, touch_hi=NAN, miss_up=NAN, miss_dn=NAN)
    mu = an["mU"].to_numpy(dtype=bool)[s]
    md = an["mD"].to_numpy(dtype=bool)[s]
    return dict(
        n=nF,
        cover=1.0 - float((mu | md).mean()),
        miss_up=float(mu.mean()),
        miss_dn=float(md.mean()),
        touch_lo=float(an["mS"].to_numpy(dtype=bool)[s].mean()),
        touch_hi=float(an["mR"].to_numpy(dtype=bool)[s].mean()),
    )
