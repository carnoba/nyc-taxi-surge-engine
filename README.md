# NYC Taxi Surge Pricing Engine


<img width="2688" height="1512" alt="NYC_Image (2)" src="https://github.com/user-attachments/assets/61605503-197a-4d31-9029-ce25a0890dcc" />




Streamlit dashboard and training pipeline for NYC taxi zone-hour surge forecasting.

## What this repo contains

- `app.py`: Streamlit dashboard (serving entrypoint). Loads model artifacts from `output/models/`.
- `train_modal.py`: leak-free Modal training script (downloads public TLC data + Open-Meteo weather, trains XGBoost, writes artifacts).
- `etl_pipeline.py`, `feature_engineering.py`, `model_training.py`, `run_pipeline.py`: earlier local PySpark pipeline scripts (kept for reference; not required for Streamlit serving).

## Run the dashboard locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

- Repository: `carnoba/nyc-taxi-surge-engine`
- Branch: `main`
- Main file path: `app.py`
- Python version: 3.11
- Secrets: none required

Use `requirements.txt` for the hosted app (lightweight; no PySpark/Java/Modal). Use `requirements-pipeline.txt` only for the legacy local PySpark pipeline scripts.

## Training history & leakage audit

- **Earlier iteration:** prototyped and run on a constrained local workstation (Intel Core i5 3rd-gen, 16 GB RAM, 120 GB SSD) using partitioned Parquet and memory-safe batching. During audit, the original trip-level formulation was flagged for direct target leakage (`demand_60min`, `supply_baseline`, `demand_zscore` and related current-window demand columns were present in `X` while the target was derived from them) and synthetic weather features.
- **Current serving model:** redesigned as a leak-free zone-hour forecasting pipeline and trained end-to-end on **Modal** cloud compute (`cpu=4, memory=16GB`, 10.5s wall time) using real public NYC TLC Yellow Taxi 2024 Parquet data (`yellow_tripdata_2024-01.parquet`, `yellow_tripdata_2024-02.parquet`; 5,972,150 raw rows / 5,949,019 cleaned rows; 2024-01-01 00:00 to 2024-02-29 23:00) plus real historical hourly weather from the Open-Meteo Archive API (NYC Central Park approx). This replaced the temporary synthetic demo artifacts from commit `972294d`.

## Leak-free design (current model)

- **Grain:** one row per `(PULocationID, pickup_hour)`.
- **Grid:** complete hourly grid per active zone (zones with >= 500 trips in Jan–Feb 2024; 134 zones). Missing hours filled with `demand=0`. Zone-hour rows: 192,960; model rows after lag warmup: train 131,856 / val 38,592.
- **Target:** `surge_ratio = clip(demand / train_baseline, 0.25, 5.0)`. Dashboard displays `surge_multiplier = clip(pred, 1.0, 5.0)`.
- **Baseline:** `train_baseline` = mean demand by `(PULocationID, hour, day_of_week)` computed from **train rows only** (fallbacks: zone-hour mean, zone mean, global train mean; clipped `>= 1.0`). Used as evaluation/app denominator, not an `X` feature.
- **Split:** chronological 80/20 by `pickup_hour` (no shuffle). Split hour: `2024-02-18 00:00:00` (train hours 1152 / val hours 288).
- **Features (21):** time (`hour`, `day_of_week`, `day_of_month`, `is_weekend`, `is_rush_hour`, `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`), location (`PULocationID`), past-only demand lags/rolls (`demand_lag_1h`, `demand_lag_2h`, `demand_lag_24h`, `demand_lag_168h`, `demand_roll_3h_mean`, `demand_roll_24h_mean`; all from `shift(>=1)` within zone), real weather (`temperature_f`, `precipitation_in`, `wind_speed_mph`, `is_rain`, `is_snow`).
- **Dropped (leakage / post-facto):** `demand_60min`, `demand_30min`, `demand_15min`, `supply_baseline`, `demand_zscore`, `demand_acceleration`, `demand_trend`, `fare_amount`, `total_amount`, `fare_per_mile`, `fare_per_minute`, `trip_distance`, `trip_duration_minutes`, `speed_mph`, `congestion_indicator`, `DOLocationID`, `passenger_count`.

## Validation (chronological holdout)

Metrics on the unseen chronological 20% tail (2024-02-18 00:00 onward). Lower RMSE/MAE and higher R² is better.

| Model | RMSE | MAE | R² |
|---|---:|---:|---:|
| XGBoost (`reg:squarederror`, hist) | 0.6870 | 0.4383 | 0.1301 |
| Global train mean baseline | 0.7447 | 0.5262 | -0.0220 |
| Seasonal naive (lag-168h / baseline) | 0.8897 | 0.5435 | -0.4591 |
| Persistence (lag-1h / baseline) | 0.9504 | 0.5861 | -0.6648 |

Leakage check: no `X` feature uses `t >= pickup_hour`; `train_baseline` is train-only; XGBoost R² is realistic (0.13), not suspiciously perfect.

## Reproduce training

```bash
pip install modal
modal run train_modal.py
```

The script downloads public NYC TLC parquet files and Open-Meteo weather inside Modal, trains the model, and writes `output/models/{surge_model.json,feature_names.json,feature_importance.csv,zone_baselines.csv,metrics.json}` locally.

## Legacy local pipeline

The original PySpark scripts remain in the repo for reference. They require Java/Spark and raw NYC TLC data (not included).

```bash
pip install -r requirements-pipeline.txt
python run_pipeline.py
```
