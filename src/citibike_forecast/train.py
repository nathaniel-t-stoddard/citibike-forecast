"""Train and evaluate the 30- and 60-minute models on trip history.

Time split: everything before the cutoff trains (and builds the station profiles); the
last two weeks test. Baselines: no change, and the station profile alone.
Writes models/, data/profiles.parquet and docs/benchmarks.json.
"""

import json
import sys
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd

from citibike_forecast.features import FEATURES, HORIZONS, calendar, clip_recent, daytype

FLOWS = Path("data/flows.parquet")
MODELS = Path("models")
QUANTILES = (0.1, 0.9)


def grid(cutoff: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Every station x 15-minute bin, zero-filled, with net flow and horizon targets."""
    con = duckdb.connect()
    df = con.execute(f"""
        WITH active AS (  -- stations seen in both periods, with real use
          SELECT station FROM '{FLOWS}'
          GROUP BY station
          HAVING sum(departures + arrivals) >= 300
             AND min(bin) < TIMESTAMP '{cutoff}' AND max(bin) >= TIMESTAMP '{cutoff}'
        ),
        bins AS (
          SELECT unnest(generate_series(
            (SELECT min(bin) FROM '{FLOWS}'), TIMESTAMP '{end}', INTERVAL 15 MINUTE)) AS bin
        )
        SELECT a.station, b.bin,
               coalesce(f.arrivals - f.departures, 0)::INT AS net,
               coalesce(f.arrivals + f.departures, 0)::INT AS moves
        FROM active a CROSS JOIN bins b
        LEFT JOIN '{FLOWS}' f ON f.station = a.station AND f.bin = b.bin
        ORDER BY a.station, b.bin
    """).df()
    g = df.groupby("station", sort=False)["net"]
    # Change over the next h minutes: bins t, t+15, ... (the bin starting now is the future).
    for h in HORIZONS:
        k = h // 15
        df[f"y_{h}"] = g.transform(lambda s, k=k: s[::-1].rolling(k, min_periods=k).sum()[::-1])
        df[f"recent_{h}"] = clip_recent(
            g.transform(lambda s, k=k: s.shift(1).rolling(k, min_periods=k).sum())
        )
    return df.dropna().reset_index(drop=True)


def profiles(train: pd.DataFrame) -> pd.DataFrame:
    """Mean future change per station x daytype x slot, from training data only."""
    p = (
        train.groupby(["station", "daytype", "slot"], observed=True)
        .agg(profile_30=("y_30", "mean"), profile_60=("y_60", "mean"), activity=("moves", "mean"))
        .reset_index()
    )
    return p


def add_features(df: pd.DataFrame, prof: pd.DataFrame | None = None) -> pd.DataFrame:
    df = pd.concat([df, calendar(df["bin"])], axis=1)
    df["daytype"] = daytype(df["weekend"], df["holiday"])
    if prof is not None:
        df = df.merge(prof, on=["station", "daytype", "slot"], how="left")
        df[["profile_30", "profile_60", "activity"]] = df[
            ["profile_30", "profile_60", "activity"]
        ].fillna(0.0)
    return df


def mae(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean(np.abs(y - p)))


def main(cutoff_s: str = "2026-11-16") -> None:
    cutoff = pd.Timestamp(cutoff_s)
    end = pd.Timestamp("2026-11-30 22:45")
    df = add_features(grid(cutoff, end))
    train_raw, test_raw = df[df["bin"] < cutoff], df[df["bin"] >= cutoff]
    prof = profiles(train_raw)
    train = train_raw.merge(prof, on=["station", "daytype", "slot"], how="left")
    test = test_raw.merge(prof, on=["station", "daytype", "slot"], how="left").fillna(
        {"profile_30": 0.0, "profile_60": 0.0, "activity": 0.0}
    )
    MODELS.mkdir(exist_ok=True)
    prof.to_parquet("data/profiles.parquet", index=False)
    # Busy daytime bins are what a visitor looks at; report them separately from the whole grid.
    busy = (test["activity"] >= 1.0) & test["slot"].between(6 * 4, 23 * 4)
    report = {
        "train": [str(train["bin"].min()), str(train["bin"].max())],
        "test": [str(test["bin"].min()), str(test["bin"].max())],
        "stations": int(test["station"].nunique()),
        "test_rows": len(test),
        "busy_rows": int(busy.sum()),
        "horizons": {},
    }
    rng = np.random.default_rng(7)
    sample = rng.random(len(train)) < 0.35  # keeps training under a few minutes
    for h in HORIZONS:
        y_tr, y_te = train[f"y_{h}"].to_numpy(), test[f"y_{h}"].to_numpy()
        params = {"learning_rate": 0.05, "num_leaves": 63, "min_data_in_leaf": 200,
                  "feature_fraction": 0.9, "bagging_fraction": 0.8, "bagging_freq": 1,
                  "verbose": -1}
        point = lgb.train({**params, "objective": "l1"},
                          lgb.Dataset(train.loc[sample, FEATURES], y_tr[sample]), 400)
        point.save_model(MODELS / f"delta_{h}.txt")
        pred = point.predict(test[FEATURES])
        bands = {}
        for q in QUANTILES:
            m = lgb.train({**params, "objective": "quantile", "alpha": q},
                          lgb.Dataset(train.loc[sample, FEATURES], y_tr[sample]), 300)
            m.save_model(MODELS / f"delta_{h}_q{int(q * 100)}.txt")
            bands[q] = m.predict(test[FEATURES])
        lo, hi = np.minimum(bands[0.1], pred), np.maximum(bands[0.9], pred)
        res = {}
        for name, mask in (("all", np.ones(len(test), bool)), ("busy", busy.to_numpy())):
            y = y_te[mask]
            res[name] = {
                "model": round(mae(y, pred[mask]), 3),
                "no_change": round(mae(y, 0 * y), 3),
                "profile": round(mae(y, test[f"profile_{h}"].to_numpy()[mask]), 3),
                "band_coverage": round(float(np.mean((y >= lo[mask] - 0.5) & (y <= hi[mask] + 0.5))), 3),
            }
        report["horizons"][str(h)] = res
        print(h, json.dumps(res))
    Path("docs").mkdir(exist_ok=True)
    Path("docs/benchmarks.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
