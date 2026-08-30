from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / 'data'
DATABASE_DIR = PROJECT_ROOT / 'database'
MODELS_DIR = PROJECT_ROOT / 'models'
REPORTS_DIR = PROJECT_ROOT / 'reports'

DB_PATH = DATABASE_DIR / 'aquadc.db'
CSV_PATH = DATA_DIR / 'water_usage_hourly.csv'
FORECAST_PATH = DATA_DIR / 'forecast_next_24h.csv'
MODEL_PATH = MODELS_DIR / 'best_water_model.joblib'
MODEL_META_PATH = MODELS_DIR / 'model_metadata.json'
ANOMALY_PATH = DATA_DIR / 'anomaly_scores.csv'

TARGET_COLUMN = 'total_water_consumption_l'
