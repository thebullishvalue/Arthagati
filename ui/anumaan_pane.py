"""
Arthagati — Anumaan, drawn: the pane under the mood chart, its marks on the
mood chart, and the reading under both.

The engine is core/anumaan.py (anumaan.pine v2.8 on the Mood Score); its series
reach the view as ``AN_*`` columns of the mood frame. This module only draws
them, in the script's grammar:

THE PANE, top to bottom on screen (as in the script)
    STRETCH LADDER  thin · how many of four horizons closed outside their cone
    TREND           the move over a quarter, a half and a year, in σ
    landing band    the learned edges the surprise is judged against
    SURPRISE        the H-session move ÷ the move forecast H sessions ago;
                    solid when the score left the landing band
    RISK            calm · normal · stressed, where risk stands in its last 500
    RISK MOMENTUM   thin · risk rising · steady · falling

    The pane's axis is REVERSED, as the mood axis above it is: a score that
    rose hangs below zero, so a column points the way the mood line moved.
    Bearish stays above the axis on every signal pane of the stack.

    Every sign and word reads the SCREEN, as the colours do: +, "up" and
    "above" are up the screen, where the mood line went when the score FELL.
    The tick labels, the surprise hover, the TREND and LADDER words and the
    Trend card count that way. The engine's own series keep the score's
    sign (u, T, ladUp, ladDn); they are negated or swapped only for display.
    Levels on the mood chart (cone, touch levels, landing band) are
    positions on its axis, so they stay in mood-score points.

THE MOOD CHART
    The landing band (the cone drawn H sessions ago, at today's row), and from
    the last row the forward cone with its two touch levels.

THE PALETTE, BY MEANING (the script's, in the app's colours)
    emerald / rose  direction ON SCREEN: emerald where the mood line went up
                    the screen (the score fell), rose where it went down (the
                    score rose). The mood axis is reversed, so this is the
                    script's green-up / red-down mirrored. Bright for the
                    short horizon (columns, ladder), deep for the trend tape.
                    The rest of the app keeps emerald for a bullish score.
    slate           no direction, no reading; also the cone family
    amber           risk, and only risk. Calm is the absence of amber.
    One transparency ladder, so the same strength means the same thing:
    solid 1.0 · committed 0.6 · quiet 0.35 · faint 0.2 · warming 0.1
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from ui import format as fmt
from ui.theme import chart_color, panel_bg, _chart_theme

# Geometry, in σ. Columns and band are clipped at ±CLIP so the tapes keep their
# place and nothing can stretch the scale.
CLIP = 3.5
TAPE_Y, TAPE_H = 4.3, 0.40          # inner tapes: trend and risk
OUT_Y, OUT_H = 5.15, 0.22           # outer tapes: ladder and risk momentum
Y_RANGE = [5.6, -5.6]               # reversed: falling mood above the axis
TICKS = [-3, -2, -1, 0, 1, 2, 3]
# Labelled by the screen: the reversed axis puts −3 at the top, and up the
# screen is +, as it is everywhere the pane speaks.
TICK_TEXT = ["+3", "+2", "+1", "0", "−1", "−2", "−3"]

# The transparency ladder, as alpha.
A_SOLID, A_FIRM, A_QUIET, A_FAINT, A_WARM = 1.0, 0.6, 0.35, 0.2, 0.1

_DAY_MS = 86_400_000.0


def columns_of(df: pd.DataFrame) -> pd.DataFrame:
    """The engine's series out of the mood frame, under their script names."""
    cols = [c for c in df.columns if c.startswith("AN_")]
    return df[cols].rename(columns=lambda c: c[3:])


def available(df: pd.DataFrame) -> bool:
    return "AN_u" in df.columns


# ── colour ──────────────────────────────────────────────────────────────────
def _rgb(hex_: str) -> tuple[int, int, int]:
    h = hex_.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _mix(a: str, b: str, w: float) -> str:
    """``a`` moved a share ``w`` of the way toward ``b``."""
    (r1, g1, b1), (r2, g2, b2) = _rgb(a), _rgb(b)
    return "#{:02X}{:02X}{:02X}".format(round(r1 + (r2 - r1) * w), round(g1 + (g2 - g1) * w),
                                        round(b1 + (b2 - b1) * w))


def _rgba(hex_: str, alpha: float) -> str:
    r, g, b = _rgb(hex_)
    return f"rgba({r},{g},{b},{max(0.0, min(1.0, float(alpha))):.3f})"


def _ramp(x, x0, x1, a0, a1):
    """color.from_gradient between two alphas of one hue: linear, clamped."""
    t = np.clip((np.asarray(x, dtype=float) - x0) / (x1 - x0), 0.0, 1.0)
    return a0 + (a1 - a0) * t


def palette() -> dict:
    """The script's palette in the active appearance's colours.

    ``up`` and ``dn`` are the SCORE's direction. Their colours follow the line
    on screen: on the reversed mood axis a score that rose moved down, so it
    takes rose, and one that fell moved up and takes emerald.
    """
    bg = panel_bg()
    up, dn = chart_color("rose"), chart_color("emerald")
    return dict(
        up=up, dn=dn,
        # The same direction on the long horizon: deeper, toward the ground.
        upd=_mix(up, bg, 0.30), dnd=_mix(dn, bg, 0.30),
        neut=chart_color("slate"), cone=chart_color("slate"),
        gold=chart_color("amber"), text=_chart_theme()["hover_text"],
    )


# ── the pane ────────────────────────────────────────────────────────────────
def _widths(dates: pd.Series) -> np.ndarray:
    """Each row's span to the next, in ms, so a tape reads as one strip across
    weekends and holidays rather than a comb."""
    t = dates.astype("int64").to_numpy() / 1e6
    if len(t) < 2:
        return np.full(len(t), _DAY_MS)
    gap = np.diff(t)
    return np.r_[gap, np.median(gap)]


def add_pane(fig: go.Figure, df: pd.DataFrame, row: int, *, span_ms: float) -> None:
    """The surprise columns, the landing band and the four tapes, on ``row``.

    ``span_ms`` is the whole x-range the figure will show; a column is never
    drawn narrower than about a pixel of it.
    """
    an = columns_of(df)
    P = palette()
    x = df["DATE"]
    u = an["u"].to_numpy(dtype=float)
    settled = an["settled"].to_numpy(dtype=bool)
    miss = an["mU"].to_numpy(dtype=bool) | an["mD"].to_numpy(dtype=bool)
    tr = an["trRaw"].to_numpy(dtype=int)

    # COLUMNS. Opacity is the measured event: solid when the score left the
    # landing band. Hue is description: coloured when the trend backs the
    # move, neutral when it does not; a miss the trend does not back is the
    # brightest neutral, never the grey that means "nothing".
    col_colors = []
    for ui_, ok, ms, t in zip(u, settled, miss, tr):
        if not ok or np.isnan(ui_):
            col_colors.append(_rgba(P["neut"], A_WARM))
            continue
        with_ = (ui_ >= 0.0 and t == 2) or (ui_ < 0.0 and t == 0)
        hue = (P["up"] if ui_ >= 0.0 else P["dn"]) if with_ else P["neut"]
        if ms:
            col_colors.append(_rgba(hue if with_ else P["text"], A_SOLID))
        else:
            col_colors.append(_rgba(hue, A_QUIET if with_ else A_FAINT))
    w_col = max(0.72 * _DAY_MS, span_ms / 1000.0)
    fig.add_trace(go.Bar(
        x=x, y=np.clip(u, -CLIP, CLIP), width=w_col, offset=-w_col / 2.0,
        marker=dict(color=col_colors, line=dict(width=0)),
        name="Surprise", showlegend=False,
        # Signed by the screen: a column above zero (the score fell) reads +.
        customdata=[[("—" if np.isnan(v) else f"{0.0 - v:+.2f}σ")] for v in u],
        hovertemplate="%{fullData.name}: %{customdata[0]}<extra></extra>",
    ), row=row, col=1)

    # The landing band the surprise is judged against, clipped as the columns are.
    for col, sign in (("bU", 1.0), ("bD", -1.0)):
        b = an[col].to_numpy(dtype=float)
        fig.add_trace(go.Scattergl(
            x=x, y=np.clip(sign * b, -CLIP, CLIP), mode="lines",
            line=dict(color=_rgba(P["cone"], 0.6), width=1),
            hoverinfo="skip", showlegend=False,
        ), row=row, col=1)

    # ── the tapes ──────────────────────────────────────────────────────────
    T = an["T"].to_numpy(dtype=float)
    tAbs = np.abs(T)
    t_alpha = np.where(tAbs < 0.5, _ramp(tAbs, 0.0, 0.5, A_WARM, A_QUIET), _ramp(tAbs, 0.5, 1.5, 0.70, A_SOLID))
    trend_c = [_rgba(P["neut"], A_WARM) if np.isnan(v) else _rgba(P["upd"] if v >= 0 else P["dnd"], a)
               for v, a in zip(T, t_alpha)]

    lad_ok = an["ladOk"].to_numpy(dtype=bool)
    ladX = an["ladX"].to_numpy(dtype=float)
    ladN = an["ladN"].to_numpy(dtype=float)
    lad_c = []
    for ok, lx, ln in zip(lad_ok, ladX, ladN):
        if not ok:
            lad_c.append(_rgba(P["neut"], A_WARM))
            continue
        hue = P["up"] if lx >= 0.0 else P["dn"]
        a = A_SOLID if ln >= 3 else 0.28 if ln >= 1 else float(_ramp(abs(lx), 0.0, 1.0, A_WARM, 0.18))
        lad_c.append(_rgba(hue, a))

    reg_ok = an["regOk"].to_numpy(dtype=bool)
    reg = an["regRaw"].to_numpy(dtype=int)
    prk = an["prk"].to_numpy(dtype=float)
    risk_c = []
    for ok, rg, p in zip(reg_ok, reg, prk):
        if not ok:
            risk_c.append(_rgba(P["neut"], A_WARM))
        elif rg == 2:
            risk_c.append(_rgba(P["gold"], float(_ramp(p, 200.0 / 3.0, 100.0, A_FIRM, A_SOLID))))
        elif rg == 1:
            risk_c.append(_rgba(P["gold"], float(_ramp(p, 100.0 / 3.0, 200.0 / 3.0, A_QUIET, 0.45))))
        else:
            risk_c.append(_rgba(P["gold"], float(_ramp(p, 0.0, 100.0 / 3.0, 0.05, 0.14))))

    rMom = an["rMom"].to_numpy(dtype=float)
    rmS = an["rmS"].to_numpy(dtype=int)
    mom_c = []
    for v, s in zip(rMom, rmS):
        if np.isnan(v):
            mom_c.append(_rgba(P["neut"], A_WARM))
        elif s == 2:
            mom_c.append(_rgba(P["gold"], float(_ramp(abs(v), 0.10, 0.40, A_QUIET, A_FIRM))))
        elif s == 0:
            mom_c.append(_rgba(P["neut"], float(_ramp(abs(v), 0.10, 0.40, A_QUIET, 0.5))))
        else:
            mom_c.append(_rgba(P["neut"], A_FAINT))

    w = _widths(x)
    # On the reversed axis negative y is UP the screen: trend and ladder on top,
    # risk and its momentum underneath, as the script lays them out.
    for name, colors, centre, half in (
        ("Tape · trend", trend_c, -TAPE_Y, TAPE_H),
        ("Tape · stretch ladder", lad_c, -OUT_Y, OUT_H),
        ("Tape · risk", risk_c, TAPE_Y, TAPE_H),
        ("Tape · risk momentum", mom_c, OUT_Y, OUT_H),
    ):
        fig.add_trace(go.Bar(
            x=x, y=np.full(len(x), 2.0 * half), base=centre - half, width=w, offset=0.0,
            marker=dict(color=colors, line=dict(width=0)),
            name=name, hoverinfo="skip", showlegend=False,
        ), row=row, col=1)

    # The tapes' names, right of the last row: what each says now.
    last = an.iloc[-1]
    words = reading_words(last)
    x_last = x.iloc[-1]
    xref, yref = _refs(fig, row)
    for y, text, colour in (
        (-(TAPE_Y + OUT_Y) / 2.0, f"LADDER {words['ladder']}<br>TREND {words['trend']}", words["trend_ink"]),
        ((TAPE_Y + OUT_Y) / 2.0, f"RISK {words['risk']}<br>MOMENTUM {words['momentum']}",
         P["gold"] if words["risk_hot"] else P["neut"]),
    ):
        fig.add_annotation(
            x=x_last, y=y, xref=xref, yref=yref,
            text=text, showarrow=False, xanchor="left", xshift=8, align="left",
            font=dict(size=9, color=colour, family="JetBrains Mono, monospace"),
        )


def _refs(fig: go.Figure, row: int) -> tuple[str, str]:
    """The x and y references of ``row``'s primary axes ('x2', 'y3', …). A row
    with a secondary axis shifts every y-axis after it by one, so they are read
    off the figure rather than counted."""
    sp = fig.get_subplot(row, 1)
    return (sp.xaxis.plotly_name.replace("axis", ""), sp.yaxis.plotly_name.replace("axis", ""))


# ── on the mood chart ───────────────────────────────────────────────────────
def add_overlay(fig: go.Figure, df: pd.DataFrame, *, H: int, cover: float, touch: float,
                row: int = 1) -> list[np.ndarray]:
    """The landing band, and from the last row the forward cone and the touch
    levels. Returns the y-values drawn, so the caller can fit the axis to them."""
    an = columns_of(df)
    P = palette()
    x = df["DATE"]
    drawn: list[np.ndarray] = []

    # THE LANDING BAND: the cone drawn H sessions ago, at today's row. A score
    # outside it is a miss, and the column under it is solid. Dotted: the
    # index on this pane's second axis is a solid line in the same neutral.
    # (Scatter, not Scattergl: WebGL lines do not take a dash.)
    for col, show in (("landUp", True), ("landDn", False)):
        y = np.clip(an[col].to_numpy(dtype=float), -100.0, 100.0)
        drawn.append(y)
        fig.add_trace(go.Scatter(
            x=x, y=y, mode="lines", name=f"Landing band {cover:.0f}%",
            legendgroup="an-land", showlegend=show,
            line=dict(color=_rgba(P["cone"], 0.6), width=1, dash="dot"),
            hoverinfo="skip",
        ), row=row, col=1, secondary_y=False)

    last = an.iloc[-1]
    sig, qU, qD = float(last["sig"]), float(last["qU"]), float(last["qD"])
    if not (np.isfinite(sig) and np.isfinite(qU) and np.isfinite(qD)):
        return drawn
    m0 = float(df["Mood_Score"].iloc[-1])
    d0 = pd.Timestamp(x.iloc[-1])
    steps = pd.bdate_range(d0 + pd.offsets.BDay(1), periods=H)
    cx = [d0] + list(steps)
    root = np.sqrt(np.arange(H + 1, dtype=float))

    # THE FORWARD CONE: an open outline, no fill. Present, not focal.
    for q, sign in ((qU, 1.0), (qD, -1.0)):
        y = np.clip(m0 + sign * q * sig * root, -100.0, 100.0)
        drawn.append(y)
        fig.add_trace(go.Scatter(
            x=cx, y=y, mode="lines", line=dict(color=_rgba(P["cone"], 0.7), width=1),
            hoverinfo="skip", showlegend=False,
        ), row=row, col=1, secondary_y=False)

    # THE TOUCH LEVELS: thin dashes across the cone, keeping their side's
    # colour, named in small neutral text just past its far end, clear of the
    # cone's own edges. Named by where they sit on screen: on the reversed
    # axis the score's low touch is the upper one.
    lo = float(np.clip(last["touchLo"], -100.0, 100.0))
    hi = float(np.clip(last["touchHi"], -100.0, 100.0))
    for y, colour, label in ((lo, P["dn"], "upper touch"), (hi, P["up"], "lower touch")):
        if not np.isfinite(y):
            continue
        drawn.append(np.array([y]))
        fig.add_trace(go.Scatter(
            x=[cx[0], cx[-1]], y=[y, y], mode="lines",
            line=dict(color=_rgba(colour, 0.6), width=1, dash="dash"),
            hoverinfo="skip", showlegend=False,
        ), row=row, col=1, secondary_y=False)
        fig.add_annotation(
            x=cx[-1], y=y, xref="x", yref="y", text=f"{label} {y:+.1f}", showarrow=False,
            xanchor="left", yanchor="middle", xshift=4,
            font=dict(size=9, color=_rgba(P["cone"], 0.9), family="JetBrains Mono, monospace"),
        )
    return drawn


# ── words ───────────────────────────────────────────────────────────────────
def reading_words(last: pd.Series) -> dict:
    """What each tape says on one row, in the script's words, read off the
    screen: "up" and "above" are up the reversed axis, where the line goes
    when the score falls. ``trend_sigma`` is signed the same way."""
    P = palette()
    T = float(last["T"])
    tr = int(last["trRaw"])
    rm = float(last["rMom"])
    rmS = int(last["rmS"])
    reg_ok = bool(last["regOk"])
    reg = int(last["regRaw"])
    lad_ok = bool(last["ladOk"])
    # ladUp counts horizons that closed above their cone in SCORE, which on the
    # reversed axis is below it on screen; ladDn the other way.
    above, below = int(last["ladDn"]), int(last["ladUp"])
    if not lad_ok:
        ladder = "warming"
    elif above == 0 and below == 0:
        ladder = "inside"
    else:
        ladder = " ".join(p for p in ((f"{above} above" if above else ""),
                                      (f"{below} below" if below else "")) if p)
    return dict(
        # trRaw 0 is a falling score: the line trends up the screen.
        trend="warming" if np.isnan(T) else ("up" if tr == 0 else "down" if tr == 2 else "flat"),
        trend_sigma=0.0 - T,
        trend_ink=P["up"] if tr == 2 and not np.isnan(T) else P["dn"] if tr == 0 and not np.isnan(T) else P["neut"],
        ladder=ladder,
        risk="warming" if not reg_ok else ("calm" if reg == 0 else "stressed" if reg == 2 else "normal"),
        momentum="warming" if np.isnan(rm) else ("rising" if rmS == 2 else "falling" if rmS == 0 else "steady"),
        risk_hot=(reg_ok and reg == 2) or (not np.isnan(rm) and rmS == 2),
    )


def _pct(x: float) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{100.0 * x:.0f}%"


def reading_cards(mood_df: pd.DataFrame, window_df: pd.DataFrame, *, H: int, cover: float,
                  touch: float) -> list[dict]:
    """The script's table, as the page's KPI strip: the cone, the touch levels,
    this series' record of both, risk, and trend."""
    from core.anumaan import record

    an_all = columns_of(mood_df)
    last = an_all.iloc[-1]
    m0 = float(mood_df["Mood_Score"].iloc[-1])
    rec = record(an_all)
    rec_w = record(columns_of(window_df))
    words = reading_words(last)
    sH = float(last["sH"])
    if not np.isfinite(sH):
        return [{"label": "Anumaan", "value": "Warming",
                 "subtext": "The risk forecast needs a year of rows before its first reading",
                 "color_class": "neutral", "icon": "cpu"}]

    lo, hi = float(np.clip(last["lower"], -100, 100)), float(np.clip(last["upper"], -100, 100))
    tlo, thi = float(np.clip(last["touchLo"], -100, 100)), float(np.clip(last["touchHi"], -100, 100))
    off = abs(rec["cover"] - cover / 100.0) > 0.03 if rec["n"] else False
    rec_recent = float(last["covRecent"])
    tr = int(last["trRaw"])
    return [
        {"label": f"Cone · {cover:.0f}%", "value": f"{fmt.num(lo, 1, signed=True)} to {fmt.num(hi, 1, signed=True)}",
         "subtext": f"Where the score should be {H} sessions on, from {m0:+.1f}",
         "color_class": "neutral", "icon": "target",
         "tooltip": f"The cone is m ± q · σ · √{H}. q is learned: every forecast made "
                    f"{H} sessions ago is settled, a miss widens it and a hit narrows it until the score "
                    f"lands inside {cover:.0f}% of the time on this series. It is a range, not a target."},
        {"label": f"Touch levels · {touch:.0f}%",
         "value": f"{fmt.num(tlo, 1, signed=True)} / {fmt.num(thi, 1, signed=True)}",
         "subtext": f"Upper / lower on screen, each reached within {H} sessions "
                    f"{touch:.0f}% of the time",
         "color_class": "neutral", "icon": "move-horizontal",
         "tooltip": "anumaan.pine's long and short stops. The axis is reversed, so the upper level is "
                    "the score's low and the lower level its high, each settled on the furthest the line "
                    "went that way over the horizon. Nothing is held in a score, so here they are touch "
                    "levels: how far the line should reach, not where a position is closed."},
        {"label": "Record", "value": f"{_pct(rec['cover'])} held",
         "subtext": f"Cone, target {cover:.0f}% · upper / lower touch {_pct(rec['touch_lo'])} / "
                    f"{_pct(rec['touch_hi'])}, "
                    f"target {touch:.0f}% · {rec['n']:,} settled forecasts",
         "color_class": "warning" if off else "neutral", "icon": "check-circle",
         "tooltip": f"This series' own record: how often the cone held and how often the upper and "
                    f"lower touch were reached. Last 250 forecasts: cone {_pct(rec_recent)}. In the chart's window: "
                    f"cone {_pct(rec_w['cover'])} over {rec_w['n']:,}. Amber when the cone is more than "
                    f"3 points off its target."},
        {"label": "Risk", "value": f"±{sH:.1f} pts",
         "subtext": f"One standard {H}-session move · {words['risk']} · {words['momentum']}",
         "color_class": "warning" if words["risk_hot"] else "neutral", "icon": "activity",
         "tooltip": "Risk is the score's own one-session changes, blended over 5, 22 and 252 sessions. "
                    "Where it stands among its last 500 readings: calm, normal or stressed (thirds). "
                    "Momentum: whether it rose or fell more than 10% over one horizon."},
        {"label": "Trend", "value": f"{words['trend']} {fmt.num(words['trend_sigma'], 1, signed=True)}σ",
         "subtext": f"Ladder {words['ladder']} · {max(2, H // 2)}, {H}, {2 * H}, {4 * H} sessions",
         # Read and coloured as the tape is: by the line on screen. Up is emerald.
         "color_class": "success" if tr == 0 else "danger" if tr == 2 else "neutral",
         "icon": {"up": "trending-up", "down": "trending-down"}.get(words["trend"], "move-horizontal"),
         "tooltip": "Trend: the line's move on screen over 63, 126 and 252 sessions, each in units of the "
                    "move today's risk says is usual, averaged. The axis is reversed, so up means the score "
                    "fell. Up past +0.5σ, down past −0.5σ. Ladder: how many of four horizons closed "
                    "above or below their own cone, on screen."},
    ]
