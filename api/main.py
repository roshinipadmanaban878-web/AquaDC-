from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.config import ANOMALY_PATH, CSV_PATH, DB_PATH, FORECAST_PATH, MODEL_PATH
from src.data_pipeline import build_and_store_dataset
from src.database import history_metrics, latest_metrics, load_dataframe
from src.ml_pipeline import run_full_ml_pipeline
from src.recommendations import generate_recommendations


def ensure_runtime_data():
    auto_generate = os.getenv('AUTO_GENERATE_MODEL', 'false').lower() == 'true'
    if not auto_generate:
        return
    if not MODEL_PATH.exists():
        if not CSV_PATH.exists() or not DB_PATH.exists():
            build_and_store_dataset(num_months=9)
        try:
            run_full_ml_pipeline(CSV_PATH)
        except Exception:
            pass


allowed_origins = [
    origin.strip()
    for origin in os.getenv('ALLOWED_ORIGINS', 'http://localhost:3000,http://127.0.0.1:3000').split(',')
    if origin.strip()
]

app = FastAPI(title='AquaDC API', version='1.0.0')
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=['*'],
    allow_headers=['*'],
)


@app.on_event('startup')
def startup_event():
    ensure_runtime_data()


@app.get('/api/current')
def current_metrics():
    latest = latest_metrics(DB_PATH)
    if latest.empty:
        return {'status': 'no_data', 'data': None}
    row = latest.iloc[0].to_dict()
    row['timestamp'] = str(row['timestamp'])
    return {'status': 'ok', 'data': row}


@app.get('/api/history')
def history(limit: int = 200):
    data = history_metrics(limit=limit, db_path=DB_PATH)
    if data.empty:
        return {'status': 'no_data', 'data': []}
    data = data.copy()
    data['timestamp'] = data['timestamp'].astype(str)
    return {'status': 'ok', 'data': data.to_dict(orient='records')}


@app.get('/api/forecast')
def forecast():
    if not Path(FORECAST_PATH).exists():
        ensure_runtime_data()
    forecast_df = pd.read_csv(FORECAST_PATH)
    forecast_df['timestamp'] = forecast_df['timestamp'].astype(str)
    return {'status': 'ok', 'data': forecast_df.to_dict(orient='records')}


@app.get('/api/anomalies')
def anomalies():
    anomaly_file = Path(ANOMALY_PATH)
    if not anomaly_file.exists():
        return {'status': 'ok', 'data': []}
    df = pd.read_csv(anomaly_file)
    if df.empty:
        return {'status': 'ok', 'data': []}
    df = df.copy()
    df['timestamp'] = df['timestamp'].astype(str)
    return {'status': 'ok', 'data': df.to_dict(orient='records')}


@app.get('/api/recommendations')
def recommendations():
    if not Path(CSV_PATH).exists() or not Path(DB_PATH).exists():
        ensure_runtime_data()
    df = load_dataframe(DB_PATH)
    forecast_df = pd.read_csv(FORECAST_PATH) if Path(FORECAST_PATH).exists() else pd.DataFrame()
    anomalies = pd.read_csv(ANOMALY_PATH).to_dict(orient='records') if Path(ANOMALY_PATH).exists() else []
    items = generate_recommendations(df, forecast_df, anomalies)
    return {'status': 'ok', 'data': items}


@app.get('/health')
def health():
    return {'status': 'ok'}


@app.get('/')
def index():
    return {'status': 'ok', 'service': 'AquaDC API'}
