"""Turn Citi Bike's monthly trip files into net flow per station per 15-minute bin.

Citi Bike publishes trips, not station counts, so history gives us flows: bikes that left
and arrived at each station. The live feed gives counts; the model predicts the change.
"""

import sys
import zipfile
from pathlib import Path

import duckdb

BIN_MINUTES = 15
RAW = Path("data/raw")
OUT = Path("data/flows.parquet")


def extract(zip_path: Path, into: Path) -> list[Path]:
    """Unzip every CSV in a monthly archive (some months nest zips or folders)."""
    into.mkdir(parents=True, exist_ok=True)
    found: list[Path] = []
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            if name.startswith("__MACOSX") or name.endswith("/"):
                continue
            target = into / Path(name).name
            if name.endswith(".csv"):
                if not target.exists():
                    target.write_bytes(z.read(name))
                found.append(target)
            elif name.endswith(".zip"):
                target.write_bytes(z.read(name))
                found += extract(target, into)
    return found


def build(months: list[str]) -> None:
    csvs: list[Path] = []
    for m in months:
        csvs += extract(RAW / f"{m}.zip", RAW / m)
    files = ", ".join(f"'{p}'" for p in sorted(set(csvs)))
    con = duckdb.connect()
    con.execute(f"""
        CREATE TABLE trips AS
        SELECT CAST(started_at AS TIMESTAMP) AS started_at,
               CAST(ended_at AS TIMESTAMP) AS ended_at,
               CAST(start_station_id AS VARCHAR) AS start_id,
               CAST(end_station_id AS VARCHAR) AS end_id
        FROM read_csv([{files}], union_by_name = true, all_varchar = true, header = true)
    """)
    total = con.execute("SELECT count(*) FROM trips").fetchone()[0]
    con.execute(f"""
        COPY (
          WITH moves AS (
            SELECT start_id AS station, time_bucket(INTERVAL {BIN_MINUTES} MINUTE, started_at) AS bin,
                   1 AS departures, 0 AS arrivals
            FROM trips WHERE start_id IS NOT NULL AND start_id <> ''
            UNION ALL
            SELECT end_id, time_bucket(INTERVAL {BIN_MINUTES} MINUTE, ended_at), 0, 1
            FROM trips WHERE end_id IS NOT NULL AND end_id <> ''
          )
          SELECT station, bin, sum(departures)::INT AS departures, sum(arrivals)::INT AS arrivals
          FROM moves GROUP BY ALL ORDER BY station, bin
        ) TO '{OUT}' (FORMAT parquet)
    """)
    stats = con.execute(f"""
        SELECT count(DISTINCT station), min(bin), max(bin), sum(departures), sum(arrivals)
        FROM '{OUT}'
    """).fetchone()
    print(f"{total:,} trips -> {OUT}: {stats[0]:,} stations, {stats[1]} to {stats[2]}, "
          f"{stats[3]:,} departures, {stats[4]:,} arrivals")


if __name__ == "__main__":
    build(sys.argv[1:] or ["202609", "202610", "202611"])
