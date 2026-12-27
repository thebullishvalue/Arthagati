"""The Anumaan pane's labels never stand over the newest rows."""

import re
from pathlib import Path

import pandas as pd
from plotly.subplots import make_subplots

from ui import anumaan_pane, theme


def _pane():
    src = Path(anumaan_pane.__file__).read_text(encoding="utf-8")
    names = set(re.findall(r'"(\w+)"', src))
    df = pd.DataFrame({f"AN_{n}": [0.5] * 60 for n in names})
    df["DATE"] = pd.date_range("2026-09-01", periods=60)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True)
    anumaan_pane.add_pane(fig, df, 2, span_ms=60 * 86_400_000.0)
    return fig


def test_the_tapes_names_stand_outside_the_pane():
    notes = [a for a in _pane().layout.annotations if "LADDER" in a.text or "MOMENTUM" in a.text]
    assert len(notes) == 2
    assert {(a.y, a.yanchor) for a in notes} == {(1.0, "bottom"), (0.0, "top")}      # above the plot, and below it
    assert all(a.yref.endswith("domain") and "<br>" not in a.text for a in notes)


def test_the_second_axis_is_labelled_outside_the_plot():
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    theme.style_secondary_axis(fig, row=1, col=1)
    assert fig.layout.yaxis2.ticklabelposition in (None, "outside")
