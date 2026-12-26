# NYC Taxi Surge Pricing Engine

Streamlit dashboard and PySpark/XGBoost pipeline for NYC TLC taxi surge-pricing simulation.

## What this repo contains

- `app.py`: Streamlit simulation dashboard (serving entrypoint). Loads lightweight model artifacts from `output/models/`.
- `etl_pipeline.py`, `feature_engineering.py`, `model_training.py`, `run_pipeline.py`: offline PySpark/XGBoost pipeline scripts (not required for Streamlit Cloud serving).
- `output/models/`: small schema-compatible demo artifacts used by the hosted dashboard.

## Data and model note

The pipeline is designed for NYC TLC trip data (2.8M+ rows) with feature engineering and XGBoost training. The hosted Streamlit app does **not** load raw trip data. It uses bundled demo model artifacts (`surge_model.json`, `feature_names.json`, `feature_importance.csv`) so the app can run on Streamlit Community Cloud.

The demo artifacts are synthetic-trained and schema-compatible for interactive simulation. For production metrics, run the full pipeline locally and replace the files in `output/models/`.

## Run the dashboard locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

- Repository: `carnoba/nyc-taxi-surge-engine`
- Branch: `main`
- Main file path: `app.py`
- Python version: 3.11+ recommended
- Secrets: none required

Use `requirements.txt` for the hosted app (lightweight, no PySpark/Java). Use `requirements-pipeline.txt` only for local pipeline/training work.

## Pipeline (local/offline)

The pipeline scripts require a Java/Spark environment and the raw NYC TLC dataset (not included in this repo).

```bash
pip install -r requirements-pipeline.txt
python run_pipeline.py
```
