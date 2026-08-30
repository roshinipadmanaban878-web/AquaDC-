from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor
import shap

from src.config import ANOMALY_PATH, CSV_PATH, FORECAST_PATH, MODEL_META_PATH, MODEL_PATH, TARGET_COLUMN


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values('timestamp').reset_index(drop=True)
    df['hour'] = df['timestamp'].dt.hour
    df['weekday'] = df['timestamp'].dt.dayofweek
    df['month'] = df['timestamp'].dt.month
    df['weekend'] = (df['weekday'] >= 5).astype(int)
    df['lag_1'] = df[TARGET_COLUMN].shift(1)
    df['lag_24'] = df[TARGET_COLUMN].shift(24)
    df['rolling_mean_3'] = df[TARGET_COLUMN].shift(1).rolling(window=3, min_periods=1).mean()
    df['rolling_mean_24'] = df[TARGET_COLUMN].shift(1).rolling(window=24, min_periods=1).mean()
    df['workload_cooling_interaction'] = df['server_workload_pct'] * df['cooling_load_pct']
    df['temp_cooling_interaction'] = df['ambient_temperature_c'] * df['cooling_load_pct']
    df['water_flow_cooling_ratio'] = df['water_flow_l_min'] / np.maximum(df['cooling_load_pct'], 1)
    df['tank_level_risk'] = 100 - df['tank_level_pct']
    return df


def clean_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    df = engineer_features(df)
    feature_cols = [
        'server_workload_pct', 'ambient_temperature_c', 'humidity_pct', 'cooling_load_pct',
        'water_flow_l_min', 'tank_level_pct', 'reused_water_l', 'hour', 'weekday', 'month',
        'weekend', 'lag_1', 'lag_24', 'rolling_mean_3', 'rolling_mean_24',
        'workload_cooling_interaction', 'temp_cooling_interaction', 'water_flow_cooling_ratio',
        'tank_level_risk'
    ]
    df = df.dropna(subset=feature_cols + [TARGET_COLUMN]).copy()
    return df, feature_cols


def mape(actual: pd.Series, predicted: pd.Series) -> float:
    actual = np.asarray(actual)
    predicted = np.asarray(predicted)
    mask = actual != 0
    return np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100


def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    metrics = {
        'MAE': mean_absolute_error(y_test, pred),
        'RMSE': rmse,
        'R2': r2_score(y_test, pred),
        'MAPE': mape(y_test, pred),
    }
    metrics['predictions'] = pred
    return metrics


def train_and_evaluate_models(df: pd.DataFrame):
    df_model, feature_cols = clean_feature_frame(df)
    X = df_model[feature_cols]
    y = df_model[TARGET_COLUMN]

    split_idx = int(len(df_model) * 0.7)
    val_idx = int(len(df_model) * 0.85)

    X_train = X.iloc[:split_idx]
    X_val = X.iloc[split_idx:val_idx]
    X_test = X.iloc[val_idx:]

    y_train = y.iloc[:split_idx]
    y_val = y.iloc[split_idx:val_idx]
    y_test = y.iloc[val_idx:]

    models = {
        'Linear Regression': LinearRegression(),
        'Random Forest': RandomForestRegressor(n_estimators=300, random_state=42, min_samples_leaf=2),
        'XGBoost': XGBRegressor(
            objective='reg:squarederror',
            n_estimators=400,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
        )
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        metrics = evaluate_model(model, X_test, y_test)
        results[name] = metrics

    best_model_name = min(results, key=lambda key: results[key]['RMSE'])
    best_model = models[best_model_name]
    best_model.fit(pd.concat([X_train, X_val]), pd.concat([y_train, y_val]))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)

    metadata = {
        'best_model': best_model_name,
        'features': feature_cols,
        'scores': {k: {metric: float(value) for metric, value in v.items() if metric != 'predictions'} for k, v in results.items()}
    }
    MODEL_META_PATH.write_text(json.dumps(metadata, indent=2), encoding='utf-8')

    return results, best_model_name, feature_cols


def forecast_next_24h(model_path: str | Path = MODEL_PATH, data_path: str | Path = CSV_PATH):
    model = joblib.load(model_path)
    df = pd.read_csv(data_path)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = engineer_features(df)

    latest = df.iloc[-1].copy()
    last_ts = pd.Timestamp(latest['timestamp'])
    future = []
    for i in range(24):
        ts = last_ts + pd.Timedelta(hours=i + 1)
        row = {
            'timestamp': ts,
            'server_workload_pct': float(np.clip((latest['server_workload_pct'] + np.sin(ts.hour / 24 * 2 * np.pi) * 6 + (ts.dayofweek > 4) * 6) + (np.random.default_rng(42).normal(0, 2)), 25, 98)),
            'ambient_temperature_c': float(np.clip(latest['ambient_temperature_c'] + 0.8 * np.sin(ts.hour / 24 * 2 * np.pi) + 0.6 * np.cos(ts.dayofweek / 7 * 2 * np.pi), 10, 38)),
            'humidity_pct': float(np.clip(latest['humidity_pct'] + 0.15 * np.cos(ts.hour / 24 * 2 * np.pi), 25, 90)),
            'cooling_load_pct': float(np.clip((latest['cooling_load_pct'] + 0.15 * np.sin(ts.hour / 24 * 2 * np.pi) * 12) + (ts.hour > 15) * 4, 25, 95)),
            'water_flow_l_min': float(np.clip(latest['water_flow_l_min'] + 0.2 * np.sin(ts.hour / 24 * 2 * np.pi) * 30, 55, 260)),
            'tank_level_pct': float(np.clip(latest['tank_level_pct'] - 0.15, 20, 96)),
            'reused_water_l': float(np.clip(latest['reused_water_l'] * 1.02, 80, 2500)),
        }
        future.append(row)
    next_df = pd.DataFrame(future)
    next_df = engineer_features(pd.concat([df, next_df], ignore_index=True))
    next_df = next_df.iloc[-24:].copy()

    feature_names = json.loads(MODEL_META_PATH.read_text(encoding='utf-8'))['features'] if MODEL_META_PATH.exists() else [
        'server_workload_pct', 'ambient_temperature_c', 'humidity_pct', 'cooling_load_pct', 'water_flow_l_min', 'tank_level_pct', 'reused_water_l', 'hour', 'weekday', 'month', 'weekend', 'lag_1', 'lag_24', 'rolling_mean_3', 'rolling_mean_24', 'workload_cooling_interaction', 'temp_cooling_interaction', 'water_flow_cooling_ratio', 'tank_level_risk'
    ]
    X_forecast = next_df[feature_names]
    pred = model.predict(X_forecast)
    forecast = next_df[['timestamp']].copy()
    forecast['predicted_water_l'] = pred
    forecast['timestamp'] = pd.to_datetime(forecast['timestamp'])
    forecast.to_csv(FORECAST_PATH, index=False)
    return forecast


def detect_anomalies(df: pd.DataFrame):
    df = engineer_features(df).dropna().reset_index(drop=True)
    features = [
        'server_workload_pct', 'ambient_temperature_c', 'humidity_pct', 'cooling_load_pct',
        'water_flow_l_min', 'tank_level_pct', 'reused_water_l', 'hour', 'weekday', 'month',
        'weekend', 'lag_1', 'lag_24', 'rolling_mean_3', 'rolling_mean_24',
        'workload_cooling_interaction', 'temp_cooling_interaction', 'water_flow_cooling_ratio',
        'tank_level_risk'
    ]
    model = IsolationForest(contamination=0.02, random_state=42)
    scores = model.fit_predict(df[features])
    df['anomaly'] = scores == -1
    df['anomaly_score'] = model.score_samples(df[features]) * -1
    median = df[TARGET_COLUMN].median()
    df['deviation_pct'] = ((df[TARGET_COLUMN] - median) / median) * 100
    df = df[df['anomaly']].copy()
    df.to_csv(ANOMALY_PATH, index=False)
    return df


def explain_anomaly(df: pd.DataFrame, model_path: str | Path = MODEL_PATH):
    model = joblib.load(model_path)
    feature_df = engineer_features(df).dropna().reset_index(drop=True)
    feature_names = json.loads(MODEL_META_PATH.read_text(encoding='utf-8'))['features'] if MODEL_META_PATH.exists() else [
        'server_workload_pct', 'ambient_temperature_c', 'humidity_pct', 'cooling_load_pct', 'water_flow_l_min', 'tank_level_pct', 'reused_water_l', 'hour', 'weekday', 'month', 'weekend', 'lag_1', 'lag_24', 'rolling_mean_3', 'rolling_mean_24', 'workload_cooling_interaction', 'temp_cooling_interaction', 'water_flow_cooling_ratio', 'tank_level_risk'
    ]
    X = feature_df[feature_names]
    explainer = shap.Explainer(model, X)
    shap_values = explainer(X)
    anomaly_summary = []
    for idx in range(min(5, len(feature_df))):
        row = feature_df.iloc[idx]
        values = shap_values.values[idx]
        if values.ndim == 2:
            importance = np.abs(values).mean(axis=0)
        else:
            importance = np.abs(values)
        top_features = sorted(
            [(name, float(score)) for name, score in zip(feature_names, importance)],
            key=lambda pair: pair[1],
            reverse=True,
        )[:5]
        anomaly_summary.append({
            'timestamp': row['timestamp'],
            'top_causes': top_features,
            'actual_water': float(row[TARGET_COLUMN]),
            'predicted_water': float(model.predict(X.iloc[[idx]])[0]),
        })
    return anomaly_summary


def run_full_ml_pipeline(csv_path: str | Path = CSV_PATH):
    df = pd.read_csv(csv_path)
    results, best_model_name, feature_cols = train_and_evaluate_models(df)
    forecast = forecast_next_24h(MODEL_PATH, csv_path)
    anomalies = detect_anomalies(df)
    explanation = explain_anomaly(df)
    return {
        'results': results,
        'best_model_name': best_model_name,
        'feature_cols': feature_cols,
        'forecast': forecast,
        'anomalies': anomalies,
        'explanation': explanation,
    }
