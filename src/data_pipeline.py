from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import CSV_PATH, DB_PATH
from src.database import write_dataframe_to_db


def generate_synthetic_data(num_months: int = 9, start_date: str | pd.Timestamp | None = None, seed: int = 42) -> pd.DataFrame:
    """Generate a realistic synthetic hourly dataset for data-center water consumption."""
    rng = np.random.default_rng(seed)
    if start_date is None:
        start_date = pd.Timestamp('2025-01-01 00:00:00')
    else:
        start_date = pd.Timestamp(start_date)

    hours = int(num_months * 30 * 24)
    timestamps = pd.date_range(start_date, periods=hours, freq='h')
    day_index = np.arange(hours)
    hour_of_day = timestamps.hour.to_numpy()
    day_of_week = timestamps.dayofweek.to_numpy()
    month_phase = timestamps.month.to_numpy()

    seasonal_cycle = 1.0 + 0.18 * np.sin((day_index / 30.0) * (2 * math.pi / 6.0))
    daily_cycle = 0.86 + 0.22 * np.sin((hour_of_day / 24.0) * 2 * math.pi - 1.2)
    weekly_cycle = 0.95 + 0.12 * np.cos((day_of_week / 7.0) * 2 * math.pi)
    seasonal_temp = 1.0 + 0.15 * np.sin((month_phase / 12.0) * 2 * math.pi)

    workload = (
        52
        + 18 * daily_cycle
        + 10 * weekly_cycle
        + 8 * seasonal_cycle
        + 7 * np.sin((day_index / 48.0) * 2 * math.pi)
        + rng.normal(0, 5, size=hours)
    )
    workload = np.clip(workload, 25, 98)

    ambient_temperature = (
        18
        + 8 * np.sin((hour_of_day / 24.0) * 2 * math.pi - 1.8)
        + 6 * seasonal_temp
        + 2.5 * np.sin((day_index / 120.0) * 2 * math.pi)
        + rng.normal(0, 1.4, size=hours)
    )
    ambient_temperature = np.clip(ambient_temperature, 10, 38)

    humidity = (
        52
        + 16 * np.cos((hour_of_day / 24.0) * 2 * math.pi + 1.6)
        + 6 * np.sin((day_index / 72.0) * 2 * math.pi)
        + rng.normal(0, 4.5, size=hours)
    )
    humidity = np.clip(humidity, 25, 90)

    cooling_load = (
        36
        + 0.42 * (ambient_temperature - 18)
        + 0.6 * workload
        + 10 * np.maximum(0, (65 - humidity) / 8)
        + rng.normal(0, 5, size=hours)
    )
    cooling_load = np.clip(cooling_load, 25, 95)

    baseline_water_flow = 86 + 1.15 * cooling_load + 0.7 * workload + 5 * np.sin((hour_of_day / 24.0) * 2 * math.pi)
    water_flow = baseline_water_flow + rng.normal(0, 14, size=hours)
    water_flow = np.clip(water_flow, 55, 260)

    # Build synthetic abnormal periods and events.
    anomaly_events = np.zeros(hours, dtype=bool)
    event_indices = rng.choice(hours, size=max(8, int(hours * 0.01)), replace=False)
    anomaly_events[event_indices] = True
    anomaly_events[hour_of_day == 14] = anomaly_events[hour_of_day == 14] | (rng.random((hour_of_day == 14).sum()) < 0.2)

    workload = np.where(anomaly_events, workload + rng.normal(16, 6, size=hours), workload)
    cooling_load = np.where(anomaly_events, cooling_load + rng.normal(10, 4, size=hours), cooling_load)
    water_flow = np.where(anomaly_events, water_flow + rng.normal(35, 12, size=hours), water_flow)
    ambient_temperature = np.where(anomaly_events, ambient_temperature + rng.normal(2.5, 1.5, size=hours), ambient_temperature)

    total_water_consumption_l = (
        0.95 * water_flow * 60
        + 0.52 * cooling_load * 65
        + 0.30 * workload * 12
        + rng.normal(0, 140, size=hours)
    )
    total_water_consumption_l = np.clip(total_water_consumption_l, 600, 9500)

    # Simulate tank level and reused water behavior.
    tank_level = 72 + 14 * np.sin((day_index / 48.0) * 2 * math.pi) - 0.02 * total_water_consumption_l / 60
    tank_level = np.clip(tank_level + rng.normal(0, 4, size=hours), 20, 96)

    reused_water_l = 0.18 * total_water_consumption_l + 10 * np.sin((hour_of_day / 24.0) * 2 * math.pi) + rng.normal(0, 60, size=hours)
    reused_water_l = np.clip(reused_water_l, 80, 2500)

    df = pd.DataFrame(
        {
            'timestamp': timestamps,
            'server_workload_pct': workload.round(2),
            'ambient_temperature_c': ambient_temperature.round(2),
            'humidity_pct': humidity.round(2),
            'cooling_load_pct': cooling_load.round(2),
            'water_flow_l_min': water_flow.round(2),
            'tank_level_pct': tank_level.round(2),
            'reused_water_l': reused_water_l.round(2),
            'total_water_consumption_l': total_water_consumption_l.round(2),
        }
    )

    return df


def save_dataset(df: pd.DataFrame, csv_path: str | Path = CSV_PATH, db_path: str | Path = DB_PATH):
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    write_dataframe_to_db(df, db_path)
    return df


def build_and_store_dataset(num_months: int = 9, output_csv: str | Path = CSV_PATH, output_db: str | Path = DB_PATH):
    df = generate_synthetic_data(num_months=num_months)
    return save_dataset(df, csv_path=output_csv, db_path=output_db)
