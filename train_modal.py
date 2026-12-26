"""
Leak-free NYC taxi surge model training on Modal.

- Data: NYC TLC Yellow Taxi 2024-01/02 parquet + taxi zone lookup (public CloudFront)
- Weather: Open-Meteo historical hourly weather (NYC Central Park) when available
- Grain: one row per (PULocationID, pickup_hour) for active zones
- Target: surge_ratio = clip(bucket_demand / train_baseline, 0.25, 5.0)
- Split: chronological 80/20 by pickup_hour (no shuffle)
- Baselines: global train mean, seasonal lag-168h ratio, persistence lag-1h ratio

Run: modal run train_modal.py
"""

from __future__ import annotations

import json
from datetime import UTC
from pathlib import Path

import modal

app = modal.App("nyc-taxi-surge-train")

image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "pandas>=2.1.0",
    "numpy>=1.24.0",
    "pyarrow>=14.0.0",
    "xgboost>=2.0.0",
    "scikit-learn>=1.3.0",
    "requests>=2.31.0",
)

TLC_BASE = "https://d37ci6vzurychx.cloudfront.net/trip-data"
ZONE_LOOKUP_URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv"
OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"


@app.function(image=image, timeout=60 * 60, cpu=4, memory=16 * 1024)
def train_remote(months: list[str]) -> dict:
    import io
    import time
    from datetime import datetime

    import numpy as np
    import pandas as pd
    import requests
    import xgboost as xgb
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    t0 = time.time()
    np.random.default_rng(42)

    def log(msg: str) -> None:
        print(msg, flush=True)

    # ---------- download ----------
    def fetch_bytes(url: str) -> bytes:
        log(f"download: {url}")
        r = requests.get(url, timeout=300)
        r.raise_for_status()
        return r.content

    zone_lookup = pd.read_csv(io.BytesIO(fetch_bytes(ZONE_LOOKUP_URL)))
    zone_lookup = zone_lookup.rename(columns={"LocationID": "PULocationID"})
    zone_lookup["Borough"] = zone_lookup["Borough"].fillna("Unknown")
    zone_lookup["Zone"] = zone_lookup["Zone"].fillna("Unknown")

    raw_frames = []
    raw_counts = {}
    for m in months:
        url = f"{TLC_BASE}/yellow_tripdata_{m}.parquet"
        b = fetch_bytes(url)
        df = pd.read_parquet(
            io.BytesIO(b),
            columns=["tpep_pickup_datetime", "PULocationID"],
            engine="pyarrow",
        )
        raw_counts[f"yellow_tripdata_{m}.parquet"] = len(df)
        raw_frames.append(df)
        log(f"loaded {m}: {len(df):,} rows")

    trips = pd.concat(raw_frames, ignore_index=True)
    raw_total = len(trips)

    # ---------- clean ----------
    trips["tpep_pickup_datetime"] = pd.to_datetime(trips["tpep_pickup_datetime"], errors="coerce")
    trips = trips.dropna(subset=["tpep_pickup_datetime", "PULocationID"])
    trips["PULocationID"] = trips["PULocationID"].astype(int)
    trips = trips[trips["PULocationID"].between(1, 263)]
    # keep only target months (parquet can contain spillover rows)
    month_set = set(months)
    trips = trips[trips["tpep_pickup_datetime"].dt.strftime("%Y-%m").isin(month_set)]
    trips["pickup_hour"] = trips["tpep_pickup_datetime"].dt.floor("h")
    cleaned_total = len(trips)
    min_hour = trips["pickup_hour"].min()
    max_hour = trips["pickup_hour"].max()
    log(f"cleaned rows: {cleaned_total:,} range={min_hour}..{max_hour}")

    # ---------- active zones ----------
    zone_totals = trips.groupby("PULocationID").size().rename("trip_count")
    active_zones = zone_totals[zone_totals >= 500].index.astype(int).tolist()
    trips = trips[trips["PULocationID"].isin(active_zones)]
    log(f"active zones (>=500 trips): {len(active_zones)}; trips after zone filter: {len(trips):,}")

    # ---------- aggregate to zone-hour ----------
    hourly = (
        trips.groupby(["PULocationID", "pickup_hour"], as_index=False)
        .size()
        .rename(columns={"size": "demand"})
    )

    # complete hourly grid per active zone
    full_hours = pd.date_range(min_hour, max_hour, freq="h")
    grid = pd.MultiIndex.from_product([active_zones, full_hours], names=["PULocationID", "pickup_hour"])
    grid = grid.to_frame(index=False)
    panel = grid.merge(hourly, on=["PULocationID", "pickup_hour"], how="left")
    panel["demand"] = panel["demand"].fillna(0).astype(int)
    log(f"zone-hour panel rows: {len(panel):,} (zones={len(active_zones)} hours={len(full_hours)})")

    # ---------- time features ----------
    panel["hour"] = panel["pickup_hour"].dt.hour.astype(int)
    panel["day_of_week"] = panel["pickup_hour"].dt.dayofweek.astype(int)
    panel["day_of_month"] = panel["pickup_hour"].dt.day.astype(int)
    panel["is_weekend"] = (panel["day_of_week"] >= 5).astype(int)
    panel["is_rush_hour"] = panel["hour"].isin([7, 8, 9, 16, 17, 18, 19]).astype(int)
    panel["hour_sin"] = np.sin(2 * np.pi * panel["hour"] / 24)
    panel["hour_cos"] = np.cos(2 * np.pi * panel["hour"] / 24)
    panel["dow_sin"] = np.sin(2 * np.pi * panel["day_of_week"] / 7)
    panel["dow_cos"] = np.cos(2 * np.pi * panel["day_of_week"] / 7)

    # ---------- lag features (past-only) ----------
    panel = panel.sort_values(["PULocationID", "pickup_hour"]).reset_index(drop=True)
    g = panel.groupby("PULocationID", group_keys=False)
    for lag in [1, 2, 24, 168]:
        panel[f"demand_lag_{lag}h"] = g["demand"].shift(lag)
    shifted = g["demand"].shift(1)
    panel["demand_roll_3h_mean"] = shifted.groupby(panel["PULocationID"]).rolling(3, min_periods=1).mean().reset_index(level=0, drop=True)
    panel["demand_roll_24h_mean"] = shifted.groupby(panel["PULocationID"]).rolling(24, min_periods=1).mean().reset_index(level=0, drop=True)

    # ---------- weather (real Open-Meteo) ----------
    weather_source = "none"
    weather_cols = []
    try:
        start_date = min_hour.strftime("%Y-%m-%d")
        end_date = max_hour.strftime("%Y-%m-%d")
        params = {
            "latitude": 40.7812,
            "longitude": -73.9665,
            "start_date": start_date,
            "end_date": end_date,
            "hourly": "temperature_2m,precipitation,wind_speed_10m,weather_code",
            "timezone": "America/New_York",
        }
        wr = requests.get(OPEN_METEO_URL, params=params, timeout=60)
        wr.raise_for_status()
        w = wr.json()["hourly"]
        weather = pd.DataFrame({
            "pickup_hour": pd.to_datetime(w["time"]),
            "temperature_f": (pd.Series(w["temperature_2m"], dtype=float) * 9 / 5 + 32),
            "precipitation_in": (pd.Series(w["precipitation"], dtype=float) / 25.4),
            "wind_speed_mph": (pd.Series(w["wind_speed_10m"], dtype=float) * 0.621371),
            "weather_code": pd.Series(w["weather_code"], dtype=float),
        })
        weather["is_rain"] = weather["weather_code"].between(51, 67) | weather["weather_code"].between(80, 82)
        weather["is_snow"] = weather["weather_code"].between(71, 77) | weather["weather_code"].isin([85, 86])
        weather["is_rain"] = weather["is_rain"].astype(int)
        weather["is_snow"] = weather["is_snow"].astype(int)
        weather = weather.drop(columns=["weather_code"])
        panel = panel.merge(weather, on="pickup_hour", how="left")
        for c in ["temperature_f", "precipitation_in", "wind_speed_mph", "is_rain", "is_snow"]:
            if c in panel.columns:
                panel[c] = panel[c].fillna(panel[c].median())
        weather_source = f"open-meteo archive ({start_date}..{end_date}, NYC Central Park approx)"
        weather_cols = ["temperature_f", "precipitation_in", "wind_speed_mph", "is_rain", "is_snow"]
        log(f"weather merged: {weather_source}")
    except (requests.RequestException, ValueError, KeyError, TypeError) as e:
        log(f"weather unavailable, dropping weather features: {e}")
        weather_source = f"unavailable ({e.__class__.__name__}); weather features dropped"
        weather_cols = []

    # ---------- chronological split ----------
    hours_sorted = np.array(sorted(panel["pickup_hour"].unique()))
    split_idx = int(len(hours_sorted) * 0.8)
    split_hour = hours_sorted[split_idx]
    train_mask = panel["pickup_hour"] < split_hour
    val_mask = panel["pickup_hour"] >= split_hour
    train = panel.loc[train_mask].copy()
    val = panel.loc[val_mask].copy()
    log(f"split hour: {split_hour} | train rows={len(train):,} val rows={len(val):,}")

    # ---------- train-only baselines (no future leakage) ----------
    base = (
        train.groupby(["PULocationID", "hour", "day_of_week"], as_index=False)["demand"]
        .mean()
        .rename(columns={"demand": "train_baseline"})
    )
    zone_hour_base = (
        train.groupby(["PULocationID", "hour"], as_index=False)["demand"]
        .mean()
        .rename(columns={"demand": "zone_hour_baseline"})
    )
    zone_base = (
        train.groupby(["PULocationID"], as_index=False)["demand"]
        .mean()
        .rename(columns={"demand": "zone_baseline"})
    )
    global_base = float(train["demand"].mean())

    def attach_baseline(df: pd.DataFrame) -> pd.DataFrame:
        out = df.merge(base, on=["PULocationID", "hour", "day_of_week"], how="left")
        out = out.merge(zone_hour_base, on=["PULocationID", "hour"], how="left")
        out = out.merge(zone_base, on=["PULocationID"], how="left")
        out["train_baseline"] = out["train_baseline"].fillna(out["zone_hour_baseline"])
        out["train_baseline"] = out["train_baseline"].fillna(out["zone_baseline"])
        out["train_baseline"] = out["train_baseline"].fillna(global_base).clip(lower=1.0)
        return out.drop(columns=["zone_hour_baseline", "zone_baseline"])

    train = attach_baseline(train)
    val = attach_baseline(val)

    # ---------- target ----------
    def add_target(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["surge_ratio"] = (out["demand"] / out["train_baseline"]).clip(0.25, 5.0)
        return out

    train = add_target(train)
    val = add_target(val)

    # ---------- drop rows with missing lags (warmup) ----------
    lag_cols = ["demand_lag_1h", "demand_lag_2h", "demand_lag_24h", "demand_lag_168h", "demand_roll_3h_mean", "demand_roll_24h_mean"]
    train_model = train.dropna(subset=lag_cols).copy()
    val_model = val.dropna(subset=lag_cols).copy()
    log(f"model rows after lag warmup: train={len(train_model):,} val={len(val_model):,}")

    # ---------- features ----------
    feature_cols = [
        "hour", "day_of_week", "day_of_month", "is_weekend", "is_rush_hour",
        "hour_sin", "hour_cos", "dow_sin", "dow_cos",
        "PULocationID",
        "demand_lag_1h", "demand_lag_2h", "demand_lag_24h", "demand_lag_168h",
        "demand_roll_3h_mean", "demand_roll_24h_mean",
    ] + weather_cols

    X_train = train_model[feature_cols].astype(float)
    y_train = train_model["surge_ratio"].astype(float)
    X_val = val_model[feature_cols].astype(float)
    y_val = val_model["surge_ratio"].astype(float)

    # ---------- train ----------
    dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=feature_cols)
    dval = xgb.DMatrix(X_val, label=y_val, feature_names=feature_cols)
    params = {
        "objective": "reg:squarederror",
        "max_depth": 8,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 5,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "gamma": 0.1,
        "seed": 42,
        "eval_metric": "rmse",
        "tree_method": "hist",
    }
    evals_result = {}
    booster = xgb.train(
        params,
        dtrain,
        num_boost_round=500,
        evals=[(dtrain, "train"), (dval, "val")],
        early_stopping_rounds=30,
        evals_result=evals_result,
        verbose_eval=25,
    )
    best_iteration = int(booster.best_iteration)

    # ---------- evaluate ----------
    pred = booster.predict(dval, iteration_range=(0, best_iteration + 1))
    pred = np.clip(pred, 0.25, 5.0)

    def metrics(y_true, y_pred):
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        mae = float(mean_absolute_error(y_true, y_pred))
        r2 = float(r2_score(y_true, y_pred))
        return {"rmse": rmse, "mae": mae, "r2": r2}

    # baselines (all on same val_model rows)
    global_mean = float(y_train.mean())
    pred_global = np.full_like(y_val.values, global_mean, dtype=float)
    # seasonal naive: lag_168h / train_baseline
    pred_seasonal = (val_model["demand_lag_168h"] / val_model["train_baseline"]).clip(0.25, 5.0).to_numpy(dtype=float)
    # persistence: lag_1h / train_baseline
    pred_persist = (val_model["demand_lag_1h"] / val_model["train_baseline"]).clip(0.25, 5.0).to_numpy(dtype=float)

    results = {
        "xgboost": metrics(y_val, pred),
        "baseline_global_mean": metrics(y_val, pred_global),
        "baseline_seasonal_lag_168h": metrics(y_val, pred_seasonal),
        "baseline_persistence_lag_1h": metrics(y_val, pred_persist),
    }
    log("metrics: " + json.dumps(results, indent=2))

    # leakage sanity
    if results["xgboost"]["r2"] > 0.99:
        raise RuntimeError(f"STOP-GATE: suspiciously high R2={results['xgboost']['r2']:.4f} (possible leakage)")
    if (
        results["xgboost"]["rmse"] >= results["baseline_global_mean"]["rmse"]
        and results["xgboost"]["rmse"] >= results["baseline_seasonal_lag_168h"]["rmse"]
        and results["xgboost"]["rmse"] >= results["baseline_persistence_lag_1h"]["rmse"]
    ):
        raise RuntimeError("STOP-GATE: model worse than all baselines: " + json.dumps(results))

    # ---------- feature importance ----------
    score = booster.get_score(importance_type="gain")
    imp_rows = [{"feature": k, "importance_gain": float(v)} for k, v in score.items()]
    imp = pd.DataFrame(imp_rows).sort_values("importance_gain", ascending=False)

    # ---------- zone baselines for app ----------
    # attach zone names
    z = zone_lookup[["PULocationID", "Zone", "Borough"]].drop_duplicates("PULocationID")
    app_base = base.merge(z, on="PULocationID", how="left")
    # typical lag medians from train for realistic defaults
    lag_meds = (
        train_model.groupby(["PULocationID", "hour", "day_of_week"], as_index=False)[
            ["demand_lag_1h", "demand_lag_24h", "demand_lag_168h", "demand_roll_24h_mean"]
        ]
        .median()
        .rename(columns={
            "demand_lag_1h": "typical_lag_1h",
            "demand_lag_24h": "typical_lag_24h",
            "demand_lag_168h": "typical_lag_168h",
            "demand_roll_24h_mean": "typical_roll_24h_mean",
        })
    )
    app_base = app_base.merge(lag_meds, on=["PULocationID", "hour", "day_of_week"], how="left")
    # fill missing typicals with baseline
    for c in ["typical_lag_1h", "typical_lag_24h", "typical_lag_168h", "typical_roll_24h_mean"]:
        app_base[c] = app_base[c].fillna(app_base["train_baseline"]).clip(lower=0)
    app_base["Borough"] = app_base["Borough"].fillna("Unknown")
    app_base["Zone"] = app_base["Zone"].fillna("Unknown")
    # keep compact
    app_base = app_base[["PULocationID", "Zone", "Borough", "hour", "day_of_week", "train_baseline", "typical_lag_1h", "typical_lag_24h", "typical_lag_168h", "typical_roll_24h_mean"]]
    app_base["train_baseline"] = app_base["train_baseline"].round(3)
    for c in ["typical_lag_1h", "typical_lag_24h", "typical_lag_168h", "typical_roll_24h_mean"]:
        app_base[c] = app_base[c].round(3)

    # ---------- save artifacts ----------
    model_dir = Path("/tmp/output/models")
    model_dir.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(model_dir / "surge_model.json"))
    (model_dir / "feature_names.json").write_text(json.dumps(feature_cols, indent=2), encoding="utf-8")
    imp.to_csv(model_dir / "feature_importance.csv", index=False)
    app_base.to_csv(model_dir / "zone_baselines.csv", index=False)

    metrics_payload = {
        "trained_at_utc": datetime.now(UTC).isoformat(),
        "dataset": {
            "source": "NYC TLC Yellow Taxi trip records (public CloudFront parquet)",
            "files": [f"yellow_tripdata_{m}.parquet" for m in months],
            "zone_lookup": "taxi_zone_lookup.csv",
            "raw_row_counts": raw_counts,
            "raw_rows_total": int(raw_total),
            "cleaned_rows_total": int(cleaned_total),
            "date_range": {"start": str(min_hour), "end": str(max_hour)},
            "months": months,
        },
        "aggregation": {
            "grain": "one row per (PULocationID, pickup_hour)",
            "active_zone_rule": "zones with >= 500 trips in selected months",
            "active_zone_count": len(active_zones),
            "hour_grid": "complete hourly grid per active zone; missing hours filled with demand=0",
            "zone_hour_rows": len(panel),
            "model_rows_after_lag_warmup": {"train": len(train_model), "val": len(val_model)},
        },
        "target": "surge_ratio = clip(demand / train_baseline, 0.25, 5.0); display surge_multiplier = clip(pred, 1.0, 5.0)",
        "split": {
            "type": "chronological_80_20_by_pickup_hour_no_shuffle",
            "split_hour": str(split_hour),
            "train_hours": int(split_idx),
            "val_hours": int(len(hours_sorted) - split_idx),
        },
        "weather_source": weather_source,
        "features": feature_cols,
        "leakage_audit": {
            "dropped_current_window_columns": [
                "demand_60min", "demand_30min", "demand_15min", "supply_baseline", "demand_zscore",
                "demand_acceleration", "demand_trend", "fare_amount", "total_amount", "fare_per_mile",
                "fare_per_minute", "trip_distance", "trip_duration_minutes", "speed_mph",
                "congestion_indicator", "DOLocationID", "passenger_count"
            ],
            "lag_rule": "all demand lags/rolling means computed from shift(>=1) within each PULocationID",
            "baseline_rule": "train_baseline computed from TRAIN rows only (PULocationID,hour,day_of_week) with fallbacks; used as evaluation/app denominator, not an X feature",
        },
        "model": {
            "type": "XGBoost reg:squarederror",
            "params": params,
            "best_iteration": best_iteration,
        },
        "metrics": results,
        "compute": {
            "platform": "Modal",
            "spec": "cpu=4, memory=16GB",
            "wall_seconds": round(time.time() - t0, 2),
        },
    }
    (model_dir / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    # return files
    out = {}
    for name in ["surge_model.json", "feature_names.json", "feature_importance.csv", "zone_baselines.csv", "metrics.json"]:
        out[name] = (model_dir / name).read_bytes()
    out["metrics_json"] = metrics_payload
    return out


@app.local_entrypoint()
def main():

    months = ["2024-01", "2024-02"]
    # verify Feb exists quickly
    import requests
    for m in months[:]:
        url = f"{TLC_BASE}/yellow_tripdata_{m}.parquet"
        r = requests.head(url, timeout=30)
        print(f"check {url} -> {r.status_code}")
        if r.status_code != 200:
            if m == "2024-02":
                print("Feb unavailable, falling back to Jan only")
                months = ["2024-01"]
            else:
                raise SystemExit(f"required month missing: {m}")

    result = train_remote.remote(months)
    metrics = result["metrics_json"]
    print(json.dumps(metrics, indent=2))

    out_dir = Path(__file__).resolve().parent / "output" / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ["surge_model.json", "feature_names.json", "feature_importance.csv", "zone_baselines.csv", "metrics.json"]:
        (out_dir / name).write_bytes(result[name])
        print(f"wrote {name} ({len(result[name])} bytes)")

    # hard stop gates
    r2 = metrics["metrics"]["xgboost"]["r2"]
    if r2 > 0.99:
        raise SystemExit(f"STOP-GATE: suspiciously high R2={r2}")
    print("done")
