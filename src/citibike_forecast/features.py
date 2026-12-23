"""Features shared by training (from trip flows) and live prediction (from the station feed).

Everything here must be computable at prediction time from the live feed plus the station
profiles learned in training; nothing looks into the future.
"""

import holidays
import numpy as np
import pandas as pd

BIN = pd.Timedelta(minutes=15)
HORIZONS = (30, 60)  # minutes ahead
TZ = "America/New_York"
US_HOLIDAYS = holidays.US(state="NY")
# A truck can add or remove a dozen bikes at once. Live "recent change" includes that, trip
# history does not, so the momentum features are clipped to what riders alone produce.
RECENT_CLIP = 8

FEATURES = [
    "slot",
    "dow",
    "weekend",
    "holiday",
    "profile_30",
    "profile_60",
    "activity",
    "recent_30",
    "recent_60",
]


def calendar(ts: pd.Series) -> pd.DataFrame:
    """Local-time calendar features; ts are naive local times (as in the trip files)."""
    day = ts.dt.normalize()
    return pd.DataFrame(
        {
            "slot": (ts.dt.hour * 4 + ts.dt.minute // 15).astype("int16"),
            "dow": ts.dt.dayofweek.astype("int8"),
            "weekend": (ts.dt.dayofweek >= 5).astype("int8"),
            "holiday": day.dt.date.map(lambda d: d in US_HOLIDAYS).astype("int8"),
        },
        index=ts.index,
    )


def daytype(weekend: pd.Series, holiday: pd.Series) -> pd.Series:
    return ((weekend == 1) | (holiday == 1)).astype("int8")


def clip_recent(x: pd.Series | np.ndarray) -> np.ndarray:
    return np.clip(x, -RECENT_CLIP, RECENT_CLIP)
