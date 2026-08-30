import pandas as pd

from src.data_pipeline import generate_synthetic_data
from src.database import init_db


def test_generate_synthetic_data_has_expected_columns():
    df = generate_synthetic_data(num_months=3)
    expected = {
        'timestamp', 'server_workload_pct', 'ambient_temperature_c', 'humidity_pct',
        'cooling_load_pct', 'water_flow_l_min', 'tank_level_pct', 'reused_water_l',
        'total_water_consumption_l'
    }
    assert set(df.columns) == expected
    assert len(df) > 0
    assert df['timestamp'].dtype.kind in 'Mm'


def test_init_db_creates_table():
    db_path = 'test_aquadc.db'
    engine = init_db(db_path)
    metadata = engine.connect().exec_driver_sql("SELECT name FROM sqlite_master WHERE type='table' AND name='water_metrics'")
    tables = [row[0] for row in metadata.fetchall()]
    assert 'water_metrics' in tables
