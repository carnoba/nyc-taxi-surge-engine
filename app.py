import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import xgboost as xgb

# -----------------------------------------------------------------------------
# PAGE CONFIG & STYLING
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="NYC Surge Pricing Dashboard",
    page_icon="ðŸš•",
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
    }
</style>
""",
    unsafe_allow_html=True,
)

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "output" / "models" / "surge_model.json"
FEATURE_NAMES_PATH = ROOT / "output" / "models" / "feature_names.json"
IMPORTANCE_PATH = ROOT / "output" / "models" / "feature_importance.csv"


# -----------------------------------------------------------------------------
# DATA LOADING (CACHED)
# -----------------------------------------------------------------------------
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
    return df.head(10).copy()


# -----------------------------------------------------------------------------
# DASHBOARD UI
# -----------------------------------------------------------------------------
def main():
    st.title("NYC Taxi Surge Pricing Dashboard")
    st.caption(
        "Simulation dashboard for the NYC TLC surge-pricing pipeline (XGBoost model + precomputed feature importance)."
    )

    with st.expander("Data & methodology", expanded=False):
        st.markdown(
            """
- **Pipeline (offline, not run on Streamlit Cloud):** PySpark ETL/feature engineering on NYC TLC trip records (2.8M+ rows) with weather/geospatial features, then XGBoost training.
- **This hosted app:** loads a small, schema-compatible model artifact and feature-importance table for interactive what-if simulation. It does **not** load raw 2.8M-row trip data in the browser.
- **Model artifact note:** the bundled `output/models/*` files in this repo are a lightweight demo model trained on synthetic data with the same feature schema, so the dashboard runs on Streamlit Cloud. For production metrics, run the full pipeline locally and replace the artifacts.
"""
        )

    model, feature_names = load_model()
    if model is None:
        st.error(
            "Model files not found: `output/models/surge_model.json` and `output/models/feature_names.json`."
        )
        st.info(
            "Run the local pipeline to generate production artifacts, or keep the bundled demo artifacts in `output/models/`."
        )
        return

    st.sidebar.header("Simulation controls")
    with st.sidebar:
        st.subheader("Time")
        hour = st.slider("Hour of day", 0, 23, 14, help="24-hour format")
        day_of_week = st.selectbox(
            "Day of week",
            options=[0, 1, 2, 3, 4, 5, 6],
            format_func=lambda x: ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][x],
        )

        st.subheader("Demand and supply")
        demand_60min = st.slider("Demand (last 60 min)", 1, 500, 150)
        supply_baseline = st.slider("Supply baseline (drivers)", 1, 200, 50)

        st.subheader("Weather")
        temp = st.slider("Temperature (F)", 0, 100, 72)
        precip = st.slider("Precipitation (inches)", 0.0, 2.0, 0.0, step=0.1)
        rain_flag = 1 if precip > 0.1 else 0

    # Demo z-score normalization (production pipeline computes this from training distribution).
    mean_demand = 120.0
    std_demand = 40.0
    demand_zscore = (demand_60min - mean_demand) / std_demand

    input_dict = {name: 0.0 for name in feature_names}
    input_dict.update(
        {
            "hour": float(hour),
            "day_of_week": float(day_of_week),
            "demand_60min": float(demand_60min),
            "supply_baseline": float(supply_baseline),
            "demand_zscore": float(demand_zscore),
            "temperature_f": float(temp),
            "precipitation_in": float(precip),
            "weather_is_rain": float(rain_flag),
            "is_weekend": 1.0 if day_of_week >= 5 else 0.0,
            "is_rush_hour": 1.0 if (7 <= hour <= 10 or 16 <= hour <= 20) else 0.0,
        }
    )

    input_df = pd.DataFrame([input_dict])[feature_names]
    dmatrix = xgb.DMatrix(input_df, feature_names=feature_names)
    surge_prediction = float(model.predict(dmatrix)[0])
    surge_prediction = max(1.0, min(5.0, surge_prediction))

    if surge_prediction < 1.2:
        demand_label = "Low demand"
    elif surge_prediction > 2.0:
        demand_label = "High demand"
    else:
        demand_label = "Moderate demand"

    col1, col2 = st.columns([1, 1])
    with col1:
        st.markdown(
            f"""
        <div class="metric-card">
            <h4 style='margin:0; color:#888;'>PREDICTED SURGE</h4>
            <h1 style='margin:0; font-size: 4.5rem; color:#ffcc00;'>{surge_prediction:.2f}x</h1>
            <p style='margin:0; color:#d1d5db;'>{demand_label}</p>
        </div>
        """,
            unsafe_allow_html=True,
        )

        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=surge_prediction,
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
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            font={"color": "white", "family": "Arial"},
            margin={"l": 20, "r": 20, "t": 50, "b": 20},
        )
        st.plotly_chart(fig, width='stretch')

    with col2:
        st.subheader("Model feature importance")
        importance_df = load_importance()
        if importance_df is not None and not importance_df.empty:
            fig_imp = go.Figure(
                go.Bar(
                    x=importance_df["importance_gain"],
                    y=importance_df["feature"],
                    orientation="h",
                    marker_color="#ffcc00",
                )
            )
            fig_imp.update_layout(
                title="Top features by gain (demo artifact)",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font={"color": "white"},
                yaxis={"autorange": "reversed"},
                margin={"l": 20, "r": 20, "t": 50, "b": 20},
            )
            st.plotly_chart(fig_imp, width='stretch')
        else:
            st.warning("Feature importance file not found (`output/models/feature_importance.csv`).")

        st.subheader("Input state")
        st.table(
            pd.DataFrame(
                {
                    "Feature": ["Demand z-score", "Rush hour", "Weekend", "Raining"],
                    "Value": [
                        f"{demand_zscore:.2f}",
                        "Yes" if input_dict["is_rush_hour"] else "No",
                        "Yes" if input_dict["is_weekend"] else "No",
                        "Yes" if rain_flag else "No",
                    ],
                }
            )
        )

    st.markdown("---")
    st.caption(
        "NYC Taxi Surge Engine â€” Streamlit demo. Pipeline code (PySpark/XGBoost training) remains in the repository; serving uses lightweight artifacts only."
    )


if __name__ == "__main__":
    main()

