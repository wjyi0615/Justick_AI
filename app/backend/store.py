from __future__ import annotations

import json
import sqlite3
from pathlib import Path

LOG_COLUMNS = ["as_of", "crop", "grade", "horizon", "target_date", "model_key", "price", "published", "run_id",
               "mlflow_run_id"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS prices (
    crop TEXT NOT NULL, grade TEXT NOT NULL, date TEXT NOT NULL,
    price REAL NOT NULL, intake REAL NOT NULL,
    PRIMARY KEY (crop, grade, date)
);
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY, crop TEXT NOT NULL, grade TEXT NOT NULL,
    as_of TEXT NOT NULL, metadata TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS forecasts (
    run_id TEXT NOT NULL REFERENCES runs(id), horizon INTEGER NOT NULL,
    date TEXT NOT NULL, price REAL NOT NULL,
    PRIMARY KEY (run_id, horizon)
);
CREATE TABLE IF NOT EXISTS backtest (
    crop TEXT NOT NULL, grade TEXT NOT NULL, horizon INTEGER NOT NULL, origin_date TEXT NOT NULL,
    target_date TEXT NOT NULL, actual REAL NOT NULL, prediction REAL NOT NULL, baseline REAL NOT NULL,
    trend REAL NOT NULL, model_key TEXT NOT NULL,
    PRIMARY KEY (crop, grade, horizon, origin_date)
);
CREATE TABLE IF NOT EXISTS forecast_log (
    as_of TEXT NOT NULL, crop TEXT NOT NULL, grade TEXT NOT NULL, horizon INTEGER NOT NULL,
    target_date TEXT NOT NULL, model_key TEXT NOT NULL, price REAL NOT NULL, published INTEGER NOT NULL,
    run_id TEXT NOT NULL, mlflow_run_id TEXT NOT NULL,
    PRIMARY KEY (as_of, crop, grade, horizon, model_key)
);
CREATE TABLE IF NOT EXISTS active (
    crop TEXT NOT NULL, grade TEXT NOT NULL, run_id TEXT NOT NULL REFERENCES runs(id),
    PRIMARY KEY (crop, grade)
);
"""

def connect(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=30)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    db.execute("PRAGMA busy_timeout=30000")
    return db

def initialize(path: Path):
    with connect(path) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript(SCHEMA)

def publish(path: Path, bundles: list, log=None):
    """Publish all requested series atomically after training has succeeded.
    Each bundle is (series, metadata, forecast, backtest); `log` replaces the stored forecast log."""
    initialize(path)
    db = connect(path)
    try:
        with db:
            for series, meta, forecast, backtest in bundles:
                crop, grade, rid = meta["crop"], meta["grade"], meta["run_id"]
                old = db.execute("SELECT r.as_of FROM active a JOIN runs r ON a.run_id=r.id WHERE a.crop=? AND a.grade=?", (crop, grade)).fetchone()
                if old and old["as_of"] > meta["as_of"]:
                    raise ValueError("Refusing to replace a newer active snapshot")
                db.execute("DELETE FROM prices WHERE crop=? AND grade=?", (crop, grade))
                db.executemany("INSERT INTO prices VALUES (?,?,?,?,?)", [
                    (crop, grade, str(r.date.date()), float(r.avg_price), float(r.intake))
                    for r in series.itertuples(index=False)])
                db.execute("INSERT INTO runs VALUES (?,?,?,?,?)", (rid, crop, grade, meta["as_of"], json.dumps(meta)))
                db.executemany("INSERT INTO forecasts VALUES (?,?,?,?)", [
                    (rid, int(r.horizon_days), f"{int(r.year):04d}-{int(r.month):02d}-{int(r.day):02d}", float(r.avg_price))
                    for r in forecast.itertuples(index=False)])
                db.execute("DELETE FROM backtest WHERE crop=? AND grade=?", (crop, grade))
                db.executemany("INSERT INTO backtest VALUES (?,?,?,?,?,?,?,?,?,?)", [
                    (crop, grade, int(r.horizon), str(r.origin_date)[:10], str(r.target_date)[:10],
                     float(r.actual), float(r.prediction), float(r.baseline), float(r.trend), r.model_key)
                    for r in backtest.itertuples(index=False)])
                db.execute("INSERT INTO active VALUES (?,?,?) ON CONFLICT(crop,grade) DO UPDATE SET run_id=excluded.run_id", (crop, grade, rid))
            if log is not None:
                db.execute("DELETE FROM forecast_log")
                db.executemany("INSERT INTO forecast_log VALUES (?,?,?,?,?,?,?,?,?,?)",
                               [tuple(row.values()) for row in log[LOG_COLUMNS].to_dict("records")])
    finally:
        db.close()
