from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from src.config import REPORTS_DIR


def create_eda_visuals(df: pd.DataFrame, output_dir: str | Path = REPORTS_DIR):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = df.copy()
    df['timestamp'] = pd.to_datetime(df['timestamp'])

    df.plot(x='timestamp', y='total_water_consumption_l', figsize=(12, 4), linewidth=1.2)
    plt.title('Water consumption trend')
    plt.tight_layout()
    plt.savefig(output_dir / 'water_consumption_trend.png', dpi=200)
    plt.close()

    sns.scatterplot(data=df, x='server_workload_pct', y='total_water_consumption_l', alpha=0.5)
    plt.title('Workload vs water consumption')
    plt.tight_layout()
    plt.savefig(output_dir / 'workload_vs_water.png', dpi=200)
    plt.close()

    sns.scatterplot(data=df, x='ambient_temperature_c', y='total_water_consumption_l', alpha=0.5)
    plt.title('Temperature vs water consumption')
    plt.tight_layout()
    plt.savefig(output_dir / 'temperature_vs_water.png', dpi=200)
    plt.close()

    sns.scatterplot(data=df, x='cooling_load_pct', y='total_water_consumption_l', alpha=0.5)
    plt.title('Cooling vs water consumption')
    plt.tight_layout()
    plt.savefig(output_dir / 'cooling_vs_water.png', dpi=200)
    plt.close()

    hourly = df.assign(hour=df['timestamp'].dt.hour).groupby('hour')['total_water_consumption_l'].mean()
    daily = df.assign(weekday=df['timestamp'].dt.day_name()).groupby('weekday')['total_water_consumption_l'].mean()
    weekly = df.assign(day=df['timestamp'].dt.dayofweek).groupby('day')['total_water_consumption_l'].mean()

    hourly.plot(kind='bar', figsize=(10, 4))
    plt.title('Average hourly water consumption')
    plt.tight_layout()
    plt.savefig(output_dir / 'hourly_pattern.png', dpi=200)
    plt.close()

    daily = daily.reindex(['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'])
    daily.plot(kind='bar', figsize=(10, 4))
    plt.title('Average daily water consumption')
    plt.tight_layout()
    plt.savefig(output_dir / 'daily_pattern.png', dpi=200)
    plt.close()

    weekly.plot(kind='bar', figsize=(10, 4))
    plt.title('Average weekday water consumption')
    plt.tight_layout()
    plt.savefig(output_dir / 'weekly_pattern.png', dpi=200)
    plt.close()

    corr = df[['server_workload_pct', 'ambient_temperature_c', 'humidity_pct', 'cooling_load_pct', 'water_flow_l_min', 'tank_level_pct', 'reused_water_l', 'total_water_consumption_l']].corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f')
    plt.title('Correlation heatmap')
    plt.tight_layout()
    plt.savefig(output_dir / 'correlation_heatmap.png', dpi=200)
    plt.close()

    return {
        'trend': output_dir / 'water_consumption_trend.png',
        'workload_vs_water': output_dir / 'workload_vs_water.png',
        'temperature_vs_water': output_dir / 'temperature_vs_water.png',
        'cooling_vs_water': output_dir / 'cooling_vs_water.png',
        'hourly_pattern': output_dir / 'hourly_pattern.png',
        'daily_pattern': output_dir / 'daily_pattern.png',
        'weekly_pattern': output_dir / 'weekly_pattern.png',
        'correlation_heatmap': output_dir / 'correlation_heatmap.png',
    }
