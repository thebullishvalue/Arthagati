"""The replica returns the same analogs as the app's find_similar_periods on the same truncated frame."""
from acommon import *
from common import load_app
A = load_app()
full = load(); F = app_features(full); days = full.DATE.values.astype("datetime64[D]").astype(float)
cand, cur = detrended_windows(full.Mood_Score.to_numpy(float))
warm_end = int(full.Is_Warmup.to_numpy().sum())
fn = getattr(A.find_similar_periods, "__wrapped__", A.find_similar_periods)
for t in (1200, 2500, 3600, 4400, len(full) - 1):
    app = fn(full.iloc[:t + 1].copy(), top_n=10)
    app_dates = [p["date"] for p in app]
    mine, _ = match(t, F, None, warm_end, days, cand, cur, A)
    my_dates = [full.DATE.iloc[p].strftime("%Y-%m-%d") for p in mine]
    print(t, full.DATE.iloc[t].date(), "identical" if app_dates == my_dates else f"DIFF\n  app {app_dates}\n  me  {my_dates}")
