"""The sheet: what is dropped, what is carried forward, and what happens when it cannot be read."""

import numpy as np
import pandas as pd
import pytest
import requests


def parse(app, frame):
    return app.parse_sheet(frame.to_csv(index=False))


def test_row_order_does_not_matter(app, sheet):
    gappy = sheet.copy()
    gappy.loc[400:409, "US02Y"] = np.nan
    ascending = parse(app, gappy)
    pd.testing.assert_frame_equal(parse(app, gappy.iloc[::-1]), ascending)
    # The gap holds the value from before it, not from after it.
    assert ascending["US02Y"].iloc[409] == pytest.approx(sheet["US02Y"].iloc[399])


def test_blank_future_rows_are_not_trading_days(app, sheet):
    blank = pd.DataFrame({"DATE": ["1/01/2031", "2/01/2031"]})
    pd.testing.assert_frame_equal(parse(app, pd.concat([sheet, blank])), parse(app, sheet))


def test_a_repeated_date_keeps_the_later_row(app, sheet):
    fix = sheet.tail(1).assign(NIFTY=12345.0)
    out = parse(app, pd.concat([sheet, fix]))
    assert len(out) == len(sheet)
    assert out["NIFTY"].iloc[-1] == 12345.0


def test_earnings_yield_is_unknown_where_pe_is(app, sheet):
    gappy = sheet.copy()
    gappy.loc[:4, "NIFTY50_PE"] = np.nan
    out = parse(app, gappy)
    assert out["NIFTY50_EY"].iloc[:5].isna().all()
    assert np.allclose(out["NIFTY50_EY"].iloc[5:], 100 / out["NIFTY50_PE"].iloc[5:])


def test_a_missing_anchor_is_named(app, sheet):
    with pytest.raises(app.SheetError, match="NIFTY50_PE"):
        parse(app, sheet.drop(columns="NIFTY50_PE"))
    with pytest.raises(app.SheetError):
        app.parse_sheet("")


def test_an_outage_is_not_cached_and_does_not_show_the_sheet_id(app, sheet, monkeypatch):
    class Reply:
        text = sheet.to_csv(index=False)

        def raise_for_status(self):
            pass

    def down(url, **_):
        raise requests.exceptions.HTTPError(f"500 for url: {url}")

    monkeypatch.setattr(app.time, "sleep", lambda _: None)
    monkeypatch.setattr(app.requests, "get", down)
    app.load_data.clear()
    with pytest.raises(app.SheetError) as err:
        app.load_data()
    assert app.SHEET_ID not in str(err.value) + err.value.detail
    monkeypatch.setattr(app.requests, "get", lambda url, **_: Reply())
    assert len(app.load_data()) == len(sheet)
    app.load_data.clear()


def test_revising_todays_row_changes_the_engine_key(app, sheet):
    raw = parse(app, sheet)
    revised = raw.copy()
    revised.loc[len(revised) - 1, "NIFTY50_PE"] += 0.01
    key = app._dataset_fingerprint
    assert key(raw, ["CRR"]) == key(raw.copy(), ["CRR"])
    assert key(raw, ["CRR"]) != key(revised, ["CRR"])


def test_a_pe_that_is_missing_or_not_positive_follows_the_price(app, sheet):
    clean = parse(app, sheet)
    for bad in (np.nan, 0.0, -20.0):
        out = parse(app, sheet.assign(NIFTY50_PE=[*sheet["NIFTY50_PE"][:-1], bad]))
        earnings = sheet["NIFTY"].iloc[-2] / sheet["NIFTY50_PE"].iloc[-2]
        assert out["NIFTY50_PE"].iloc[-1] == pytest.approx(sheet["NIFTY"].iloc[-1] / earnings)
        assert app._pe_notice(out)["title"] == "PE not in the sheet yet"
    assert app._pe_notice(clean) is None


def test_a_slip_in_the_newest_row_is_pointed_out(app, sheet):
    for column in ("NIFTY50_PE", "NIFTY"):
        slip = sheet.copy()
        slip.loc[len(slip) - 1, column] *= 10
        assert app._pe_notice(parse(app, slip))["title"] == "Check the newest row"


def test_the_2021_earnings_switch_is_taken_out_and_moves_no_earlier_score(app):
    from conftest import make_sheet
    whole = make_sheet(1900)                                  # 2015 to 2022
    day = pd.to_datetime(whole["DATE"], format="%d/%m/%Y")
    broken = whole.copy()
    after = day >= app.PE_BREAK_DATE
    broken.loc[after, "NIFTY50_PE"] *= 0.83
    a, b = parse(app, whole), parse(app, broken)
    score = lambda d: app._calculate_historical_mood_impl(d, [])["Mood_Score"].to_numpy()
    # The whole history is scaled by one number, near enough 0.83, so every rank and every score is as it was.
    ratio = b["NIFTY50_PE"] / a["NIFTY50_PE"]
    assert ratio[~after].nunique() <= 5 and abs(ratio.iloc[0] - 0.83) < 0.03
    raw_before = app.parse_sheet(broken[~after].to_csv(index=False))
    with app.quiet_engine_logs():
        assert np.allclose(score(b)[:len(raw_before)], score(raw_before), atol=1e-6)
    assert app._pe_break(a) is None


def test_changing_the_model_does_not_drop_what_others_use(app, monkeypatch):
    calls = []
    for name in ("load_data", "calculate_historical_mood", "calculate_wavetrend", "calculate_anumaan"):
        monkeypatch.setattr(getattr(app, name), "clear", lambda name=name: calls.append(name))
    monkeypatch.setattr(app.st, "rerun", lambda: None)
    app._apply_profile("measured", ("CRR",))
    app._apply_predictors(("US02Y",))
    assert calls == []
    app._refetch_sheet()
    assert calls == ["load_data"]
