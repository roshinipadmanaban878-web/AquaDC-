from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd
from sqlalchemy import Column, Float, Integer, String, create_engine, inspect
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from src.config import DB_PATH


class Base(DeclarativeBase):
    pass


class WaterMetric(Base):
    __tablename__ = 'water_metrics'

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(String, nullable=False, index=True)
    server_workload_pct = Column(Float)
    ambient_temperature_c = Column(Float)
    humidity_pct = Column(Float)
    cooling_load_pct = Column(Float)
    water_flow_l_min = Column(Float)
    tank_level_pct = Column(Float)
    reused_water_l = Column(Float)
    total_water_consumption_l = Column(Float)


def get_engine(db_path: str | Path | None = None):
    db_file = Path(db_path or DB_PATH)
    db_file.parent.mkdir(parents=True, exist_ok=True)
    return create_engine(f'sqlite:///{db_file.as_posix()}')


def init_db(db_path: str | Path | None = None):
    engine = get_engine(db_path)
    Base.metadata.create_all(engine)
    return engine


def write_dataframe_to_db(df: pd.DataFrame, db_path: str | Path | None = None):
    engine = init_db(db_path)
    df = df.copy()
    df['timestamp'] = df['timestamp'].dt.strftime('%Y-%m-%d %H:%M:%S')
    df.to_sql('water_metrics', engine, if_exists='replace', index=False)
    return engine


def load_dataframe(db_path: str | Path | None = None):
    engine = get_engine(db_path)
    query = 'SELECT * FROM water_metrics ORDER BY timestamp'
    return pd.read_sql(query, engine, parse_dates=['timestamp'])


def latest_metrics(db_path: str | Path | None = None):
    engine = get_engine(db_path)
    return pd.read_sql('SELECT * FROM water_metrics ORDER BY timestamp DESC LIMIT 1', engine)


def history_metrics(limit: int = 200, db_path: str | Path | None = None):
    engine = get_engine(db_path)
    return pd.read_sql(f'SELECT * FROM water_metrics ORDER BY timestamp DESC LIMIT {limit}', engine)


def table_exists(db_path: str | Path | None = None):
    engine = get_engine(db_path)
    inspector = inspect(engine)
    return 'water_metrics' in inspector.get_table_names()
