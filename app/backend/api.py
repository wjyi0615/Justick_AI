"""Read-only API for the independently rebuilt Justick demo."""
import json
import os
from contextlib import closing
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query

from app.backend.store import connect, initialize

Crop = Literal["cabbage", "onion", "potato", "radish", "sweetpotato", "tomato"]
Grade = Literal["HIGH", "SPECIAL"]
Period = Literal["daily", "weekly", "monthly"]

def create_app(db_path: Path):
    initialize(db_path)
    app = FastAPI(title="Justick historical forecasting demo", version="0.1.0")

    @app.get("/api/health")
    def health():
        with closing(connect(db_path)) as db:
            count = db.execute("SELECT COUNT(*) FROM active").fetchone()[0]
        return {"status": "ok", "published_series": count}

    @app.get("/api/catalog")
    def catalog():
        with closing(connect(db_path)) as db:
            rows = db.execute("""SELECT a.crop,a.grade,r.as_of,r.id AS run_id
                FROM active a JOIN runs r ON a.run_id=r.id ORDER BY a.crop,a.grade""").fetchall()
        return [dict(row) for row in rows]

    @app.get("/api/series/{crop}/{grade}")
    def series(crop: Crop, grade: Grade, period: Period = "daily",
               limit: int = Query(90, ge=1, le=365)):
        with closing(connect(db_path)) as db:
            if period == "daily":
                sql = """SELECT date AS label,price,intake FROM prices
                         WHERE crop=? AND grade=? ORDER BY date DESC LIMIT ?"""
            else:
                key = "strftime('%Y-%W',date)" if period == "weekly" else "strftime('%Y-%m',date)"
                sql = f"""SELECT {key} AS label,AVG(price) AS price,SUM(intake) AS intake
                         FROM prices WHERE crop=? AND grade=? GROUP BY label
                         ORDER BY label DESC LIMIT ?"""
            rows = db.execute(sql, (crop, grade, limit)).fetchall()
        return list(reversed([dict(row) for row in rows]))

    @app.get("/api/forecast/{crop}/{grade}")
    def forecast(crop: Crop, grade: Grade):
        with closing(connect(db_path)) as db:
            active = db.execute("""SELECT r.* FROM active a JOIN runs r ON r.id=a.run_id
                WHERE a.crop=? AND a.grade=?""", (crop, grade)).fetchone()
            if active is None:
                raise HTTPException(404, "No published forecast; run the batch first")
            rows = db.execute("SELECT horizon,date,price FROM forecasts WHERE run_id=? ORDER BY horizon", (active["id"],)).fetchall()
        meta = json.loads(active["metadata"])
        return {"run_id": active["id"], "as_of": active["as_of"],
                "model": meta["model"], "dataset_sha256": meta["dataset_sha256"],
                "training_code_sha256": meta.get("training_code_sha256"),
                "git": meta.get("git"), "model_params": meta.get("model_params"),
                "versions": meta.get("versions"), "cutoff": meta.get("cutoff"),
                "evaluation": meta["evaluation"], "selection": meta.get("selection"),
                "forecasts": [dict(row) for row in rows],
                "notice": "Historical replay, not a current market forecast."}

    @app.get("/api/runs/{crop}/{grade}")
    def runs(crop: Crop, grade: Grade, limit: int = Query(20, ge=1, le=100)):
        with closing(connect(db_path)) as db:
            rows = db.execute("SELECT id,as_of,metadata FROM runs WHERE crop=? AND grade=? ORDER BY id DESC LIMIT ?", (crop, grade, limit)).fetchall()
        return [{"run_id": r["id"], "as_of": r["as_of"],
                 "evaluation": json.loads(r["metadata"])["evaluation"]} for r in rows]

    return app

def app_factory():
    return create_app(Path(os.getenv("JUSTICK_STATE", "app-state")) / "justick.db")
