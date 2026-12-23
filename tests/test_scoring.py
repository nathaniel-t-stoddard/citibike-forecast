"""Scoring: a forecast meets the snapshot nearest its target time, never a far one."""

import pandas as pd

from citibike_forecast.live import append_day, score, scoreboard

T0 = pd.Timestamp("2026-12-01 12:00", tz="UTC")


def snaps(rows):
    return pd.DataFrame(rows, columns=["at", "station", "bikes"]).assign(
        at=lambda d: pd.to_datetime(d["at"], utc=True)
    )


def test_scores_against_nearest_snapshot_and_baseline(tmp_path):
    preds = pd.DataFrame({
        "made_at": [T0.isoformat()] * 2, "station": ["A", "B"], "horizon": [60, 60],
        "target_at": [(T0 + pd.Timedelta(minutes=60)).isoformat()] * 2,
        "current": [10, 5], "pred": [13.0, 5.0], "lo": [11.0, 3.0], "hi": [15.0, 7.0],
    })
    append_day(tmp_path / "predictions", preds, T0)
    s = snaps([
        (T0 + pd.Timedelta(minutes=58), "A", 14),   # 2 min from target: used
        (T0 + pd.Timedelta(minutes=75), "A", 30),   # 15 min away: ignored
        (T0 + pd.Timedelta(minutes=80), "B", 9),    # too far: B stays unscored
    ])
    now = T0 + pd.Timedelta(minutes=70)
    score(tmp_path, s, now)
    scored = pd.read_csv(tmp_path / "scored" / "2026-12-01.csv.gz", dtype={"station": str})
    assert scored[["station", "actual"]].values.tolist() == [["A", 14.0]]
    board = scoreboard(tmp_path, now)["day"]["60"]
    assert board["model"] == 1.0          # |14 - 13|
    assert board["no_change"] == 4.0      # |14 - 10|
    assert board["in_range"] == 1.0


def test_does_not_score_twice(tmp_path):
    preds = pd.DataFrame({
        "made_at": [T0.isoformat()], "station": ["A"], "horizon": [30],
        "target_at": [(T0 + pd.Timedelta(minutes=30)).isoformat()],
        "current": [3], "pred": [2.0], "lo": [1.0], "hi": [4.0],
    })
    append_day(tmp_path / "predictions", preds, T0)
    s = snaps([(T0 + pd.Timedelta(minutes=31), "A", 2)])
    for minutes in (40, 50):
        score(tmp_path, s, T0 + pd.Timedelta(minutes=minutes))
    scored = pd.read_csv(tmp_path / "scored" / "2026-12-01.csv.gz")
    assert len(scored) == 1
