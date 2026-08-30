from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.config import CSV_PATH, DB_PATH, REPORTS_DIR
from src.data_pipeline import build_and_store_dataset
from src.eda import create_eda_visuals
from src.ml_pipeline import run_full_ml_pipeline
from src.recommendations import generate_recommendations


def main():
    print('Generating synthetic AquaDC dataset...')
    df = build_and_store_dataset(num_months=9)
    print(f'Generated {len(df)} hourly records in {CSV_PATH} and {DB_PATH}')

    print('Creating EDA plots...')
    create_eda_visuals(df, REPORTS_DIR)
    print(f'EDA reports saved to {REPORTS_DIR}')

    print('Training forecast models and detecting anomalies...')
    results = run_full_ml_pipeline(CSV_PATH)
    print('Best model:', results['best_model_name'])
    print('Forecast rows:', len(results['forecast']))
    print('Anomaly rows:', len(results['anomalies']))
    print('Recommendation count:', len(generate_recommendations(df, results['forecast'], results['anomalies'].to_dict(orient='records'))))

    print('AquaDC pipeline complete.')


if __name__ == '__main__':
    main()
