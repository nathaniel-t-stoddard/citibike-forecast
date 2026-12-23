# Benchmarks

Produced by `uv run python -m citibike_forecast.train` (writes `docs/benchmarks.json`), on
Citi Bike's public trip files for September to November 2026.

## Offline: trip history

- **Train:** trips from 31 Aug to 15 Nov 2026. Station profiles are built from this period only.
- **Test:** 16 to 30 Nov 2026, 2,354 stations, 3,373,282 station × 15-minute rows.
- **Target:** the net change in bikes at a station over the next 30 or 60 minutes
  (arrivals minus departures).
- **Error:** mean absolute error, in bikes.
- **Busy:** daytime (6:00 to 23:00) rows at stations averaging at least one trip per
  15 minutes in that slot, 1,009,004 rows. These are the stations a visitor looks at.

| Horizon | Slice | Model | No change | Station profile | Model vs no change | In 10–90% range |
|---|---|---|---|---|---|---|
| 30 min | busy | **1.674** | 1.761 | 1.804 | −4.9% | 88.2% |
| 60 min | busy | **2.437** | 2.672 | 2.617 | −8.8% | 86.6% |
| 30 min | all | **0.740** | 0.765 | 0.831 | −3.3% | 91.1% |
| 60 min | all | **1.121** | 1.195 | 1.232 | −6.2% | 90.1% |

"In range" counts a change within half a bike of the 10th–90th percentile band; a perfectly
calibrated band would hold 80%, so the bands are slightly wide.

## What these numbers don't show

- **Rebalancing.** Citi Bike moves bikes by truck. Trip files don't record that, so offline
  error leaves it out. The live scoreboard includes it, and will be worse.
- **Weather.** The model has no weather input; a sudden storm is invisible to it until riders
  react and the recent-change features pick it up.
- **Recent change at start-up.** Live, the 30- and 60-minute momentum features come from the
  job's own earlier snapshots. For the first hour after the job starts they are zero.
- **The baseline is strong.** Most stations don't change much in 30 minutes, which is why
  "no change" is hard to beat and the gains are single-digit percentages.

## Live

The live scoreboard (published in `summary.json` on the `data` branch, shown on
[nathaniel-stoddard.com](https://nathaniel-stoddard.com)) scores every forecast against the
count Citi Bike reports at its target time, beside the same "no change" baseline. It reports
the last 24 hours and 7 days, and separately the stations whose count actually moved.
