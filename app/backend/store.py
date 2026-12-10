from __future__ import annotations

import json
import sqlite3
from pathlib import Path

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

def publish(path: Path, bundles: list):
    """Publish all requested series atomically after training has succeeded."""
    initialize(path)
    db = connect(path)
    try:
        with db:
            for series, meta, forecast in bundles:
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
                db.execute("INSERT INTO active VALUES (?,?,?) ON CONFLICT(crop,grade) DO UPDATE SET run_id=excluded.run_id", (crop, grade, rid))
    finally:
        db.close()
