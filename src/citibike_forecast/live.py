"""One live run: read the station feed, score earlier forecasts, make new ones, publish JSON.

Run every 10 minutes by .github/workflows/live.yml. State lives in a directory (the `data`
branch in production):

    snapshots/YYYY-MM-DD.csv.gz    every station's count at every run (future training data)
    predictions/YYYY-MM-DD.csv.gz  every forecast made, waiting to be scored
    scored/YYYY-MM-DD.csv.gz       forecasts with the real count that followed
    live.json                      every station now: count and 30/60-minute forecasts (map)
    summary.json                   scoreboard and a few featured stations (home page)

A forecast is scored against the snapshot closest to its target time, if one is within
SCORE_TOLERANCE; runs are not exactly 10 minutes apart. The baseline it must beat is "no
change": the count when the forecast was made.
"""

import argparse
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import lightgbm as lgb
import numpy as np
import pandas as pd

from citibike_forecast.features import FEATURES, HORIZONS, TZ, calendar, clip_recent, daytype

FEED = "https://gbfs.lyft.com/gbfs/2.3/bkn/en"
MODELS = Path("models")
PROFILES = Path("data/profiles.parquet")
SCORE_TOLERANCE = pd.Timedelta(minutes=6)
RECENT_TOLERANCE = pd.Timedelta(minutes=7)
KEEP_DAYS = 45
FEATURED = 4


def fetch(client: httpx.Client) -> tuple[pd.DataFrame, pd.Timestamp]:
    info = client.get(f"{FEED}/station_information.json").raise_for_status().json()
    status = client.get(f"{FEED}/station_status.json").raise_for_status().json()
    stations = pd.DataFrame(info["data"]["stations"])[
        ["station_id", "short_name", "name", "lat", "lon", "capacity"]
    ]
    st = pd.DataFrame(status["data"]["stations"])
    st = st[(st["is_installed"] == 1) & (st["is_renting"] == 1) & (st["is_returning"] == 1)]
    st = st[["station_id", "num_bikes_available", "num_docks_available"]].rename(
        columns={"num_bikes_available": "bikes", "num_docks_available": "docks"}
    )
    df = stations.merge(st, on="station_id").rename(columns={"short_name": "station"})
    at = pd.Timestamp(status["last_updated"], unit="s", tz="UTC")
    return df.dropna(subset=["station"]), at


def read_days(folder: Path, since: pd.Timestamp) -> pd.DataFrame:
    frames = []
    for f in sorted(folder.glob("*.csv.gz")):
        if pd.Timestamp(f.name[:10], tz="UTC") >= since.normalize() - pd.Timedelta(days=1):
            frames.append(pd.read_csv(f, dtype={"station": str}))
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    for c in ("at", "made_at", "target_at"):
        if c in df:
            df[c] = pd.to_datetime(df[c], utc=True, format="ISO8601")
    return df


def append_day(folder: Path, rows: pd.DataFrame, day: pd.Timestamp) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    f = folder / f"{day:%Y-%m-%d}.csv.gz"
    old = pd.read_csv(f, dtype={"station": str}) if f.exists() else None
    out = rows if old is None else pd.concat([old, rows.astype({"station": str})])
    out.to_csv(f, index=False, compression="gzip")


def nearest(snaps: pd.DataFrame, when: pd.Series, tol: pd.Timedelta) -> pd.Series:
    """Count at each station closest to `when` (aligned to when's index), NaN if none near."""
    if snaps.empty:
        return pd.Series(np.nan, index=when.index)
    left = pd.DataFrame({
        "station": when.index.get_level_values("station").astype(str),
        "t": when.reset_index(drop=True),  # keeps the time zone; .values would drop it
    })
    left["_i"] = np.arange(len(left))
    m = pd.merge_asof(
        left.sort_values("t"),
        snaps[["at", "station", "bikes"]].sort_values("at"),
        left_on="t", right_on="at", by="station", direction="nearest", tolerance=tol,
    ).sort_values("_i")
    return pd.Series(m["bikes"].to_numpy(), index=when.index)


def score(state: Path, snaps: pd.DataFrame, now: pd.Timestamp) -> None:
    preds = read_days(state / "predictions", now - pd.Timedelta(days=2))
    if preds.empty:
        return
    done = read_days(state / "scored", now - pd.Timedelta(days=2))
    if not done.empty:
        key = ["made_at", "station", "horizon"]
        preds = preds.merge(done[key].assign(_done=1), on=key, how="left")
        preds = preds[preds["_done"].isna()].drop(columns="_done")
    due = preds[preds["target_at"] <= now - SCORE_TOLERANCE / 2].copy()
    if due.empty:
        return
    due.index = pd.MultiIndex.from_arrays([due.index, due["station"]], names=["i", "station"])
    due["actual"] = nearest(snaps, due["target_at"], SCORE_TOLERANCE).to_numpy()
    # Too late to find a snapshot near the target time: drop it rather than score it unfairly.
    stale = due["target_at"] < now - pd.Timedelta(hours=2)
    due = due[due["actual"].notna() | ~stale]
    scored = due[due["actual"].notna()].reset_index(drop=True)
    if scored.empty:
        return
    for day, rows in scored.groupby(scored["made_at"].dt.strftime("%Y-%m-%d")):
        append_day(state / "scored", rows, pd.Timestamp(day))


def predict(df: pd.DataFrame, snaps: pd.DataFrame, at: pd.Timestamp) -> pd.DataFrame:
    local = at.tz_convert(TZ).tz_localize(None)
    x = df.copy()
    x = pd.concat([x, calendar(pd.Series(local, index=x.index))], axis=1)
    x["daytype"] = daytype(x["weekend"], x["holiday"])
    prof = pd.read_parquet(PROFILES)
    x = x.merge(prof, on=["station", "daytype", "slot"], how="left")
    known = x["profile_30"].notna()
    x[["profile_30", "profile_60", "activity"]] = x[
        ["profile_30", "profile_60", "activity"]
    ].fillna(0.0)
    idx = pd.Index(x["station"], name="station")
    for h in HORIZONS:
        then = pd.Series(at - pd.Timedelta(minutes=h), index=idx)
        before = nearest(snaps, then, RECENT_TOLERANCE).to_numpy()
        x[f"recent_{h}"] = clip_recent(np.nan_to_num(x["bikes"].to_numpy() - before))
    room = (x["bikes"] + x["docks"]).to_numpy()
    for h in HORIZONS:
        for suffix in ("", "_q10", "_q90"):
            model = lgb.Booster(model_file=str(MODELS / f"delta_{h}{suffix}.txt"))
            level = x["bikes"].to_numpy() + model.predict(x[FEATURES])
            x[f"p{h}{suffix}"] = np.clip(level, 0, room)
        x[f"p{h}_q10"] = np.minimum(x[f"p{h}_q10"], x[f"p{h}"])
        x[f"p{h}_q90"] = np.maximum(x[f"p{h}_q90"], x[f"p{h}"])
    x["known"] = known
    return x


def scoreboard(state: Path, now: pd.Timestamp) -> dict:
    s = read_days(state / "scored", now - pd.Timedelta(days=8))
    out: dict = {}
    for label, span in (("day", pd.Timedelta(hours=24)), ("week", pd.Timedelta(days=7))):
        part = s[s["target_at"] > now - span] if not s.empty else s
        out[label] = {}
        for h in HORIZONS:
            r = part[part["horizon"] == h] if not part.empty else part
            if r.empty:
                out[label][str(h)] = None
                continue
            err_m = (r["actual"] - r["pred"]).abs()
            err_n = (r["actual"] - r["current"]).abs()
            # Stations whose count changed are where forecasting matters; "no change" is
            # trivially right when nothing moves, so report that slice too.
            moved = r["actual"] != r["current"]
            out[label][str(h)] = {
                "n": len(r),
                "model": round(float(err_m.mean()), 3),
                "no_change": round(float(err_n.mean()), 3),
                "moved_n": int(moved.sum()),
                "moved_model": round(float(err_m[moved].mean()), 3) if moved.any() else None,
                "moved_no_change": round(float(err_n[moved].mean()), 3) if moved.any() else None,
                "in_range": round(float(((r["actual"] >= r["lo"] - 0.5)
                                         & (r["actual"] <= r["hi"] + 0.5)).mean()), 3),
            }
    hourly = []
    if not s.empty:
        r = s[(s["horizon"] == 60) & (s["target_at"] > now - pd.Timedelta(hours=24))].copy()
        if not r.empty:
            r["hour"] = r["target_at"].dt.floor("h")
            r["em"] = (r["actual"] - r["pred"]).abs()
            r["en"] = (r["actual"] - r["current"]).abs()
            g = r.groupby("hour").agg(model=("em", "mean"), no_change=("en", "mean"), n=("em", "size"))
            hourly = [
                {"hour": h.isoformat(), "model": round(v.model, 3),
                 "no_change": round(v.no_change, 3), "n": int(v.n)}
                for h, v in g.iterrows()
            ]
    out["hourly_60"] = hourly
    return out


def publish(state: Path, x: pd.DataFrame, at: pd.Timestamp, now: pd.Timestamp) -> None:
    def r(v: float) -> float:
        return round(float(v), 1)

    stations = [
        [s.station, s.name, round(s.lat, 5), round(s.lon, 5), int(s.bikes), int(s.docks),
         r(s.p30), r(s.p30_q10), r(s.p30_q90), r(s.p60), r(s.p60_q10), r(s.p60_q90)]
        for s in x[x["known"]].itertuples()
    ]
    meta = {"updated_at": now.isoformat(), "feed_at": at.isoformat(),
            "model": "lightgbm-trips-v1", "trained_on": "Citi Bike trips, September to mid-November 2026"}
    (state / "live.json").write_text(json.dumps({
        **meta,
        "columns": ["id", "name", "lat", "lon", "bikes", "docks",
                    "p30", "p30_lo", "p30_hi", "p60", "p60_lo", "p60_hi"],
        "stations": stations,
    }, separators=(",", ":")))
    busy = x[x["known"] & (x["activity"] >= 2)].copy()
    busy["move"] = (busy["p60"] - busy["bikes"]).abs()
    pick = busy.sort_values("move", ascending=False).head(FEATURED)
    featured = [
        {"id": s.station, "name": s.name, "bikes": int(s.bikes), "docks": int(s.docks),
         "p30": r(s.p30), "p60": r(s.p60), "p60_lo": r(s.p60_q10), "p60_hi": r(s.p60_q90)}
        for s in pick.itertuples()
    ]
    (state / "summary.json").write_text(json.dumps({
        **meta, "stations": int(x["known"].sum()), "featured": featured,
        "score": scoreboard(state, now),
    }, indent=1))


def prune(state: Path, now: pd.Timestamp) -> None:
    cutoff = (now - pd.Timedelta(days=KEEP_DAYS)).strftime("%Y-%m-%d")
    for folder in ("snapshots", "predictions", "scored"):
        for f in (state / folder).glob("*.csv.gz"):
            if f.name[:10] < cutoff:
                f.unlink()


def run(state: Path) -> None:
    now = pd.Timestamp(datetime.now(UTC))
    with httpx.Client(timeout=30, headers={"user-agent": "citibike-forecast (portfolio demo)"}) as c:
        df, at = fetch(c)
    if now - at > pd.Timedelta(minutes=20):
        raise SystemExit(f"Feed is stale: last updated {at}, now {now}")
    snaps = read_days(state / "snapshots", at - pd.Timedelta(days=1))
    if not snaps.empty and (snaps["at"] >= at).any():
        print(f"Feed unchanged since the last run ({at}); nothing to do")
        return
    snap = df[["station", "bikes", "docks"]].assign(at=at.isoformat())[
        ["at", "station", "bikes", "docks"]
    ]
    append_day(state / "snapshots", snap, at)
    snaps = pd.concat([snaps, snap.assign(at=at)], ignore_index=True) if not snaps.empty \
        else snap.assign(at=at)
    score(state, snaps, now)
    x = predict(df, snaps[snaps["at"] < at], at)
    rows = []
    for h in HORIZONS:
        k = x[x["known"]]
        rows.append(pd.DataFrame({
            "made_at": at.isoformat(), "station": k["station"], "horizon": h,
            "target_at": (at + timedelta(minutes=h)).isoformat(), "current": k["bikes"],
            "pred": k[f"p{h}"].round(2), "lo": k[f"p{h}_q10"].round(2),
            "hi": k[f"p{h}_q90"].round(2),
        }))
    append_day(state / "predictions", pd.concat(rows), at)
    publish(state, x, at, now)
    prune(state, now)
    print(f"{at:%Y-%m-%d %H:%M} UTC: {int(x['known'].sum())} stations forecast")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", type=Path, default=Path("state"))
    run(ap.parse_args().state)
