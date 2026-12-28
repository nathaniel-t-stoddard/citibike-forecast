# Citi Bike forecast


![Live Citi Bike Forecast preview: the app beside its headline result](docs/images/social-preview.png)

[Live forecast](https://nathaniel-stoddard.com/forecast) · [Portfolio](https://nathaniel-stoddard.com)
Live 30- and 60-minute forecasts of bike availability at every Citi Bike station in New York,
scored in public against what actually happened.

Every 5 minutes a GitHub Actions job reads Citi Bike's public station feed, records each
station's count, scores the forecasts that came due, and makes new ones. Each forecast is
compared with the simplest possible baseline, "the count won't change". If the model loses on
a given day, the scoreboard says so.

## How it works

```mermaid
flowchart LR
  trips[("Trip history<br/>s3.amazonaws.com/tripdata")] --> train["train.py<br/>flows, profiles, LightGBM"]
  train --> models[("models/<br/>point + 10th/90th percentile")]
  feed["Citi Bike feed<br/>(GBFS, every 5 min)"] --> live["live.py"]
  models --> live
  live --> state[("data branch<br/>snapshots, predictions, scores")]
  state --> site["Portfolio<br/>summary.json, live.json"]
```

1. **History.** Citi Bike publishes trips, not station counts. `trips.py` turns three months of
   trips (13.8 million) into arrivals and departures per station per 15 minutes.
2. **Model.** `train.py` learns the net change over the next 30 and 60 minutes from time of day,
   day of week, holidays, the station's usual flow for that slot, and its change over the last
   30 and 60 minutes. Three LightGBM models per horizon: the forecast and the 10th and 90th
   percentiles, which become the range.
3. **Live.** `live.py` adds the predicted change to each station's current count, clipped to
   the docks it has, and writes it with the range. Earlier forecasts are scored against the
   snapshot nearest their target time (within 6 minutes) or not at all.

## Results

Offline, on the last two weeks of November (unseen in training), at busy stations by day:

| Horizon | Model | No change | Improvement |
|---|---|---|---|
| 30 min | 1.67 bikes | 1.76 | 4.9% |
| 60 min | 2.44 bikes | 2.67 | 8.8% |

Method, all slices and caveats: [docs/benchmarks.md](docs/benchmarks.md). The offline figures
leave out the trucks that rebalance bikes; the live scoreboard includes them.

## Run it

```bash
uv sync
curl -o data/raw/202611.zip https://s3.amazonaws.com/tripdata/202611-citibike-tripdata.zip
uv run python -m citibike_forecast.trips 202611
uv run python -m citibike_forecast.train
uv run python -m citibike_forecast.live --state state
uv run pytest
```

## Next

- Retrain on the live snapshots once two weeks have been collected, so the model learns
  rebalancing too.
- Add weather from a public forecast API.

Data: [Citi Bike System Data](https://citibikenyc.com/system-data) and the
[GBFS feed](https://gbfs.citibikenyc.com/gbfs/2.3/gbfs.json), used under Citi Bike's data
license agreement.
