import json
import math
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import xgboost as xgb

# -----------------------------------------------------------------------------
# PAGE CONFIG & STYLING
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="NYC Taxi Surge Pricing Dashboard",
    page_icon="🚕",
    layout="wide",
)

st.markdown(
    """
<style>
    .metric-card {
        background-color: #1e1e1e;
        border-radius: 10px;
        padding: 20px;
        border-left: 5px solid #ffcc00;
        box-shadow: 2px 2px 10px rgba(0,0,0,0.5);
        margin-bottom: 12px;
    }
</style>
""",
    unsafe_allow_html=True,
)

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "output" / "models"
MODEL_PATH = MODEL_DIR / "surge_model.json"
FEATURE_NAMES_PATH = MODEL_DIR / "feature_names.json"
IMPORTANCE_PATH = MODEL_DIR / "feature_importance.csv"
BASELINES_PATH = MODEL_DIR / "zone_baselines.csv"
METRICS_PATH = MODEL_DIR / "metrics.json"

DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


@st.cache_resource(show_spinner=False)
def load_model():
    if not MODEL_PATH.exists() or not FEATURE_NAMES_PATH.exists():
        return None, None
    booster = xgb.Booster()
    booster.load_model(str(MODEL_PATH))
    feature_names = json.loads(FEATURE_NAMES_PATH.read_text(encoding="utf-8"))
    return booster, feature_names


@st.cache_data(show_spinner=False)
def load_importance():
    if not IMPORTANCE_PATH.exists():
        return None
    df = pd.read_csv(IMPORTANCE_PATH, usecols=["feature", "importance_gain"])
    return df.head(12).copy()


@st.cache_data(show_spinner=False)
def load_baselines():
    if not BASELINES_PATH.exists():
        return None
    df = pd.read_csv(BASELINES_PATH)
    needed = {
        "PULocationID", "Zone", "Borough", "hour", "day_of_week", "train_baseline",
        "typical_lag_1h", "typical_lag_24h", "typical_lag_168h", "typical_roll_24h_mean",
    }
    if not needed.issubset(df.columns):
        return None
    return df


@st.cache_data(show_spinner=False)
def load_metrics():
    if not METRICS_PATH.exists():
        return None
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def fmt_pct(x: float) -> str:
    return f"{x * 100:.0f}%"


def main():
    st.title("NYC Taxi Surge Pricing Dashboard")
    st.caption(
        "Leak-free zone-hour surge forecasting demo (NYC TLC 2024 data, Modal-trained XGBoost)."
    )

    metrics = load_metrics()
    with st.expander("Data & methodology", expanded=False):
        if metrics:
            d = metrics.get("dataset", {})
            a = metrics.get("aggregation", {})
            s = metrics.get("split", {})
            m = metrics.get("metrics", {})
            c = metrics.get("compute", {})
            files = ", ".join(d.get("files", []))
            split_type = s.get("type", "")
            if split_type == "chronological_80_20_by_pickup_hour_no_shuffle":
                split_label = "Chronological 80/20 by pickup_hour (no shuffle)"
            else:
                split_label = split_type.replace("_", " ").capitalize() if split_type else "Not recorded"
            st.markdown(
                f"""
- **Data:** {d.get('source', 'NYC TLC Yellow Taxi')} — {files}. Raw rows: {d.get('raw_rows_total', 0):,}; cleaned: {d.get('cleaned_rows_total', 0):,}; range: {d.get('date_range', {}).get('start', '?')} to {d.get('date_range', {}).get('end', '?')}.
- **Aggregation:** {a.get('grain', '')}. Active zones: {a.get('active_zone_count', '?')} ({a.get('active_zone_rule', '')}). Grid: {a.get('hour_grid', '')}. Zone-hour rows: {a.get('zone_hour_rows', 0):,}; model rows after lag warmup: train {a.get('model_rows_after_lag_warmup', {}).get('train', 0):,}, val {a.get('model_rows_after_lag_warmup', {}).get('val', 0):,}.
- **Split:** {split_label}. Split hour: {s.get('split_hour', '?')} (train hours={s.get('train_hours', '?')}, val hours={s.get('val_hours', '?')}).
- **Weather:** {metrics.get('weather_source', 'not recorded')}.
- **Leakage audit:** target is `surge_ratio = clip(demand / train_baseline, 0.25, 5.0)`; `train_baseline` computed from TRAIN rows only by (zone,hour,day_of_week) and used as denominator (not an X feature). No current-window demand/fare/trip columns in X; lag/rolling features use `shift(>=1)`.
- **Validation (chronological tail):** XGBoost RMSE {m.get('xgboost', {}).get('rmse', 0):.4f}, MAE {m.get('xgboost', {}).get('mae', 0):.4f}, R² {m.get('xgboost', {}).get('r2', 0):.4f} vs Global Mean RMSE {m.get('baseline_global_mean', {}).get('rmse', 0):.4f} (R² {m.get('baseline_global_mean', {}).get('r2', 0):.4f}), Seasonal lag-168h RMSE {m.get('baseline_seasonal_lag_168h', {}).get('rmse', 0):.4f} (R² {m.get('baseline_seasonal_lag_168h', {}).get('r2', 0):.4f}), Persistence lag-1h RMSE {m.get('baseline_persistence_lag_1h', {}).get('rmse', 0):.4f} (R² {m.get('baseline_persistence_lag_1h', {}).get('r2', 0):.4f}).
- **Compute:** {c.get('platform', '?')} ({c.get('spec', '?')}), wall time {c.get('wall_seconds', '?')}s. Model artifacts are synthetic-free (trained on real TLC data).
"""
            )
        else:
            st.markdown(
                "- Model/metrics metadata not found. Run `modal run train_modal.py` to generate real artifacts."
            )

    model, feature_names = load_model()
    baselines = load_baselines()
    if model is None or feature_names is None or baselines is None:
        st.error(
            "Required artifacts missing. Expected: `output/models/surge_model.json`, `feature_names.json`, `zone_baselines.csv`."
        )
        st.info("Run `modal run train_modal.py` to generate leak-free artifacts.")
        return

    # Sidebar inputs (known before the hour starts)
    st.sidebar.header("Prediction inputs")
    boroughs = sorted(baselines["Borough"].dropna().unique().tolist())
    default_borough = "Manhattan" if "Manhattan" in boroughs else boroughs[0]
    borough = st.sidebar.selectbox("Borough", boroughs, index=boroughs.index(default_borough))

    zones_df = baselines[baselines["Borough"] == borough][["PULocationID", "Zone"]].drop_duplicates().sort_values("Zone")
    zone_options = zones_df["Zone"].tolist()
    default_zone = "Midtown Center" if "Midtown Center" in zone_options else zone_options[0]
    zone_name = st.sidebar.selectbox("Zone", zone_options, index=zone_options.index(default_zone))
    pu_location = int(zones_df[zones_df["Zone"] == zone_name]["PULocationID"].iloc[0])

    day_of_week = st.sidebar.selectbox("Day of week", options=list(range(7)), format_func=lambda i: DAY_NAMES[i], index=2)
    hour = st.sidebar.slider("Hour of day (local)", 0, 23, 18)

    row = baselines[
        (baselines["PULocationID"] == pu_location)
        & (baselines["day_of_week"] == day_of_week)
        & (baselines["hour"] == hour)
    ]
    if row.empty:
        row = baselines[(baselines["PULocationID"] == pu_location)].head(1)
    row = row.iloc[0]

    train_baseline = float(row["train_baseline"])
    st.sidebar.subheader("Recent demand (known before hour)")
    lag_1h = st.sidebar.number_input("Trips 1 hour ago", min_value=0.0, max_value=5000.0, value=float(round(row["typical_lag_1h"], 1)), step=1.0)
    lag_2h = st.sidebar.number_input("Trips 2 hours ago", min_value=0.0, max_value=5000.0, value=float(round(max(row["typical_lag_1h"], 0), 1)), step=1.0)
    lag_24h = st.sidebar.number_input("Trips yesterday (same hour)", min_value=0.0, max_value=5000.0, value=float(round(row["typical_lag_24h"], 1)), step=1.0)
    lag_168h = st.sidebar.number_input("Trips last week (same hour)", min_value=0.0, max_value=5000.0, value=float(round(row["typical_lag_168h"], 1)), step=1.0)

    roll_3h = (lag_1h + lag_2h + float(row["typical_lag_1h"])) / 3.0
    roll_24h = float(row["typical_roll_24h_mean"])

    has_weather = all(c in feature_names for c in ["temperature_f", "precipitation_in", "wind_speed_mph", "is_rain", "is_snow"])
    weather_inputs = {}
    if has_weather:
        st.sidebar.subheader("Weather (forecast/observed)")
        temp_f = st.sidebar.slider("Temperature (F)", -10, 110, 38)
        precip_in = st.sidebar.slider("Precipitation (inches/hour)", 0.0, 1.0, 0.0, step=0.01)
        wind_mph = st.sidebar.slider("Wind speed (mph)", 0.0, 60.0, 8.0, step=0.5)
        is_rain = 1 if precip_in >= 0.02 and temp_f > 32 else 0
        is_snow = 1 if precip_in >= 0.02 and temp_f <= 32 else 0
        weather_inputs = {
            "temperature_f": float(temp_f),
            "precipitation_in": float(precip_in),
            "wind_speed_mph": float(wind_mph),
            "is_rain": float(is_rain),
            "is_snow": float(is_snow),
        }

    # Build feature row
    def make_input(hour_v: int, dow_v: int, lag1: float, lag2: float, lag24: float, lag168: float, roll3: float, roll24: float) -> pd.DataFrame:
        # approximate day_of_month as 15 for profile view; exact value not critical
        values = {
            "hour": float(hour_v),
            "day_of_week": float(dow_v),
            "day_of_month": 15.0,
            "is_weekend": 1.0 if dow_v >= 5 else 0.0,
            "is_rush_hour": 1.0 if hour_v in [7, 8, 9, 16, 17, 18, 19] else 0.0,
            "hour_sin": math.sin(2 * math.pi * hour_v / 24),
            "hour_cos": math.cos(2 * math.pi * hour_v / 24),
            "dow_sin": math.sin(2 * math.pi * dow_v / 7),
            "dow_cos": math.cos(2 * math.pi * dow_v / 7),
            "PULocationID": float(pu_location),
            "demand_lag_1h": float(lag1),
            "demand_lag_2h": float(lag2),
            "demand_lag_24h": float(lag24),
            "demand_lag_168h": float(lag168),
            "demand_roll_3h_mean": float(roll3),
            "demand_roll_24h_mean": float(roll24),
        }
        values.update(weather_inputs)
        # fill any missing expected feature with 0
        return pd.DataFrame([{name: float(values.get(name, 0.0)) for name in feature_names}])[feature_names]

    input_df = make_input(hour, day_of_week, lag_1h, lag_2h, lag_24h, lag_168h, roll_3h, roll_24h)
    dmatrix = xgb.DMatrix(input_df, feature_names=feature_names)
    pred_ratio_raw = float(model.predict(dmatrix)[0])
    pred_ratio_model = clamp(pred_ratio_raw, 0.25, 5.0)  # training target range
    pred_ratio_display = clamp(pred_ratio_model, 1.0, 5.0)  # surge multiplier floor
    pred_demand = pred_ratio_model * train_baseline

    if pred_ratio_display < 1.2:
        level = "Low"
    elif pred_ratio_display < 2.0:
        level = "Moderate"
    else:
        level = "High"

    raw_note = ""
    if pred_ratio_model < 1.0:
        raw_note = f"<p style='margin:6px 0 0; color:#9ca3af; font-size:0.9rem;'>Raw ratio: {pred_ratio_model:.2f}x · Surge multiplier floored at 1.00x (below baseline).</p>"
    else:
        raw_note = f"<p style='margin:6px 0 0; color:#9ca3af; font-size:0.9rem;'>Raw ratio: {pred_ratio_model:.2f}x (no floor applied).</p>"

    col1, col2 = st.columns([1, 1])
    with col1:
        st.markdown(
            f"""
        <div class="metric-card">
            <h4 style='margin:0; color:#888;'>PREDICTED SURGE MULTIPLIER</h4>
            <h1 style='margin:0; font-size: 4.2rem; color:#ffcc00;'>{pred_ratio_display:.2f}x</h1>
            <p style='margin:0; color:#d1d5db;'>{level} demand pressure · {zone_name}, {borough}</p>
            {raw_note}
        </div>
        """,
            unsafe_allow_html=True,
        )
        st.markdown(
            f"""
        <div class="metric-card">
            <h4 style='margin:0; color:#888;'>PREDICTED DEMAND VS BASELINE</h4>
            <p style='margin:0; color:#f3f4f6; font-size:1.1rem;'>Predicted: <b>{pred_demand:.1f}</b> trips/hour · Historical baseline: <b>{train_baseline:.1f}</b> trips/hour</p>
            <p style='margin:6px 0 0; color:#9ca3af; font-size:0.9rem;'>Baseline is the train-only mean for this zone/hour/day-of-week.</p>
        </div>
        """,
            unsafe_allow_html=True,
        )

        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=pred_ratio_display,
                number={"valueformat": ".2f", "suffix": "x"},
                domain={"x": [0, 1], "y": [0, 1]},
                title={"text": "Surge multiplier", "font": {"size": 22}},
                gauge={
                    "axis": {"range": [1.0, 5.0], "tickwidth": 1, "tickcolor": "white"},
                    "bar": {"color": "#ffcc00"},
                    "bgcolor": "rgba(0,0,0,0)",
                    "borderwidth": 2,
                    "bordercolor": "gray",
                    "steps": [
                        {"range": [1.0, 1.5], "color": "rgba(0, 255, 0, 0.18)"},
                        {"range": [1.5, 2.5], "color": "rgba(255, 255, 0, 0.18)"},
                        {"range": [2.5, 5.0], "color": "rgba(255, 0, 0, 0.18)"},
                    ],
                },
            )
        )
        gauge.update_layout(paper_bgcolor="rgba(0,0,0,0)", font={"color": "white"}, margin={"l": 20, "r": 20, "t": 50, "b": 20})
        st.plotly_chart(gauge, width='stretch')

    with col2:
        st.subheader("Top feature importance")
        importance_df = load_importance()
        if importance_df is not None and not importance_df.empty:
            fig_imp = go.Figure(go.Bar(x=importance_df["importance_gain"], y=importance_df["feature"], orientation="h", marker_color="#ffcc00"))
            fig_imp.update_layout(
                title="Top features by gain",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font={"color": "white"},
                yaxis={"autorange": "reversed"},
                margin={"l": 20, "r": 20, "t": 50, "b": 20},
            )
            st.plotly_chart(fig_imp, width='stretch')
        else:
            st.warning("Feature importance file not found.")

        st.subheader("Input state")
        st.table(pd.DataFrame({
            "Feature": ["Zone baseline (trips/hr)", "Lag 1h", "Lag 24h", "Lag 168h", "Rolling 24h mean (zone typical)"],
            "Value": [f"{train_baseline:.1f}", f"{lag_1h:.1f}", f"{lag_24h:.1f}", f"{lag_168h:.1f}", f"{roll_24h:.1f}"],
        }))
        st.caption("Rolling 24h mean is the train-period typical value for this zone/hour/day from `zone_baselines.csv` (not computed from the four lag inputs).")

    # 24-hour profile for selected zone/day
    st.subheader("24-hour surge profile (selected zone/day)")
    st.caption(
        "Profile uses the selected recent-demand inputs as fixed context; each hour uses that hour's train-only baseline and zone-typical rolling-24h mean from `zone_baselines.csv`. "
        "The line shows the unclamped model ratio (training range 0.25–5.0x); 1.0x is the baseline / surge floor reference."
    )
    profile_rows = []
    zone_day = baselines[(baselines["PULocationID"] == pu_location) & (baselines["day_of_week"] == day_of_week)].set_index("hour")
    for h in range(24):
        base_row_h = zone_day.loc[h] if h in zone_day.index else row
        inp = make_input(h, day_of_week, lag_1h, lag_2h, lag_24h, lag_168h, roll_3h, float(base_row_h.get("typical_roll_24h_mean", roll_24h)))
        p_raw = float(model.predict(xgb.DMatrix(inp, feature_names=feature_names))[0])
        p_model = clamp(p_raw, 0.25, 5.0)
        profile_rows.append({
            "hour": h,
            "predicted_ratio": p_model,
            "predicted_surge_display": clamp(p_model, 1.0, 5.0),
            "train_baseline": float(base_row_h.get("train_baseline", train_baseline)),
        })
    profile = pd.DataFrame(profile_rows)

    y_min = min(0.8, float(profile["predicted_ratio"].min()) - 0.05)
    y_max = max(1.5, float(profile["predicted_ratio"].max()) + 0.1)

    fig_prof = go.Figure()
    fig_prof.add_trace(go.Scatter(
        x=profile["hour"],
        y=profile["predicted_ratio"],
        mode="lines+markers",
        name="Predicted ratio (unclamped)",
        line={"color": "#ffcc00"},
    ))
    fig_prof.add_hline(y=1.0, line_dash="dash", line_color="#6b7280", annotation_text="1.0x baseline / surge floor")
    fig_prof.update_layout(
        title=f"Predicted demand/baseline ratio by hour — {zone_name} ({DAY_NAMES[day_of_week]})",
        xaxis_title="Hour of day",
        yaxis_title="Demand / baseline ratio",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "white"},
        margin={"l": 20, "r": 20, "t": 50, "b": 20},
        yaxis={"range": [y_min, y_max]},
    )
    st.plotly_chart(fig_prof, width='stretch')

    st.markdown("---")
    st.caption(
        "Model trained on real NYC TLC 2024 data (Modal). No current-window demand/fare leakage features; lags/baselines are past-only."
    )


if __name__ == "__main__":
    main()
