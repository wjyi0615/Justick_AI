"""Read-only API for the independently rebuilt Justick demo."""
import json
import os
import statistics
from contextlib import closing
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Query

from app.backend.monitoring import report
from app.backend.store import connect, initialize
from app.backend.usual import usual_report
from rebuild.crops import BOTH, BY_KEY, REGISTRY
from rebuild.data import closure_days

Crop = Literal[tuple(BY_KEY)]
Grade = Literal[BOTH]
Period = Literal["daily", "weekly", "monthly"]

# A day's intake is compared with the median of the observations before it,
# so a thin trading day (holiday eve, Saturday) can be flagged without a model.
USUAL_WINDOW = 20
USUAL_MIN = 5


def with_usual_intake(rows: list[dict]) -> list[dict]:
    for index, row in enumerate(rows):
        earlier = [r["intake"] for r in rows[max(0, index - USUAL_WINDOW):index] if r["intake"] is not None]
        row["usual_intake"] = statistics.median(earlier) if len(earlier) >= USUAL_MIN else None
    return rows


def closed_days(db) -> set[str]:
    """Near-closure days: their prices come from a few trades, so nothing is compared with them."""
    totals = pd.read_sql("SELECT date,SUM(intake) AS intake FROM prices GROUP BY date ORDER BY date", db,
                         index_col="date")["intake"]
    return set(closure_days(totals))


def usual_of(db, closed: set[str], crop: str, grade: str) -> dict:
    prices = pd.read_sql("SELECT date,price FROM prices WHERE crop=? AND grade=? ORDER BY date", db,
                         params=(crop, grade), parse_dates=["date"], index_col="date")["price"]
    return usual_report(prices[~prices.index.isin(pd.to_datetime(sorted(closed)))])


# The main page shows a month of prices and the 7-day forecast.
HOME_DAYS = 30
HOME_HORIZON = 7


def home_card(key: str, rows: list[dict], forecast: dict, usual: dict) -> dict:
    """What one card on the main page shows, cut from the other endpoints' answers."""
    blocks = (forecast["selection"] or {}).get("blocks", {})
    return {"key": key, "date": [row["label"] for row in rows], "price": [row["price"] for row in rows],
            "intake": rows[-1]["intake"], "usual_intake": rows[-1]["usual_intake"],
            "forecast": {"forecasts": [f for f in forecast["forecasts"] if f["horizon"] == HOME_HORIZON],
                         "selection": {"blocks": {label: block for label, block in blocks.items()
                                                  if HOME_HORIZON in block["horizons"]}}},
            "usual": {"now": usual["now"], "usual": usual["usual"]}}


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
        """Crops with at least one published series, in site order; the site builds its lists from this."""
        with closing(connect(db_path)) as db:
            rows = db.execute("""SELECT a.crop,a.grade,r.as_of,r.id AS run_id
                FROM active a JOIN runs r ON a.run_id=r.id""").fetchall()
        published = {}
        for row in rows:
            published.setdefault(row["crop"], {})[row["grade"]] = {"as_of": row["as_of"], "run_id": row["run_id"]}
        return [{"key": crop.key, "name": crop.name, "group": crop.group, "unit": crop.unit,
                 "grades": [{"grade": grade, **published[crop.key][grade]}
                            for grade in BOTH if grade in published[crop.key]]}
                for crop in REGISTRY if crop.key in published]

    @app.get("/api/policies")
    def policies():
        """Government announcements collected by app/ingest/policy.py, newest first."""
        path = db_path.with_name("policies.json")
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []

    @app.get("/api/series/{crop}/{grade}")
    def series(crop: Crop, grade: Grade, period: Period = "daily",
               limit: int = Query(90, ge=1, le=365)):
        with closing(connect(db_path)) as db:
            if period == "daily":
                rows = db.execute("""SELECT date AS label,price,intake FROM prices
                         WHERE crop=? AND grade=? ORDER BY date DESC LIMIT ?""",
                                  (crop, grade, limit + USUAL_WINDOW)).fetchall()
                return with_usual_intake([dict(row) for row in reversed(rows)])[-limit:]
            else:
                key = "strftime('%Y-%W',date)" if period == "weekly" else "strftime('%Y-%m',date)"
                sql = f"""SELECT {key} AS label,AVG(price) AS price,SUM(intake) AS intake
                         FROM prices WHERE crop=? AND grade=? GROUP BY label
                         ORDER BY label DESC LIMIT ?"""
            rows = db.execute(sql, (crop, grade, limit)).fetchall()
        return list(reversed([dict(row) for row in rows]))

    # Every stored day for the stock-style chart, in columns to keep the static
    # JSON small (~2,700 days since 2018). Weekly and monthly candles are built
    # from these days in the browser.
    @app.get("/api/history/{crop}/{grade}")
    def history(crop: Crop, grade: Grade):
        with closing(connect(db_path)) as db:
            rows = db.execute("""SELECT date AS label,price,intake FROM prices
                     WHERE crop=? AND grade=? ORDER BY date""", (crop, grade)).fetchall()
        rows = with_usual_intake([dict(row) for row in rows])
        return {"date": [row["label"] for row in rows], "price": [row["price"] for row in rows],
                "intake": [row["intake"] for row in rows], "usual_intake": [row["usual_intake"] for row in rows]}

    @app.get("/api/usual/{crop}/{grade}")
    def usual(crop: Crop, grade: Grade):
        with closing(connect(db_path)) as db:
            return usual_of(db, closed_days(db), crop, grade)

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
                "model": meta["model"], "model_key": meta.get("model_key"),
                "horizon_models": meta.get("horizon_models"), "dataset_sha256": meta["dataset_sha256"],
                "training_code_sha256": meta.get("training_code_sha256"),
                "git": meta.get("git"), "model_params": meta.get("model_params"),
                "versions": meta.get("versions"), "cutoff": meta.get("cutoff"),
                "report_cutoff": meta.get("report_cutoff"), "windows": meta.get("windows"), "report": meta.get("report"),
                "evaluation": meta["evaluation"], "selection": meta.get("selection"),
                "explanations": meta.get("explanations", {}),
                "forecasts": [dict(row) for row in rows],
                "notice": "Historical replay, not a current market forecast."}

    # Every card of the main page in one answer, so the page makes one request however many crops there are.
    @app.get("/api/home/{grade}")
    def home(grade: Grade):
        with closing(connect(db_path)) as db:
            published = {row["crop"] for row in db.execute("SELECT crop FROM active WHERE grade=?", (grade,))}
            closed = closed_days(db)
            usual = {crop: usual_of(db, closed, crop, grade) for crop in published}
        return [home_card(crop.key, series(crop.key, grade, "daily", HOME_DAYS), forecast(crop.key, grade), usual[crop.key])
                for crop in REGISTRY if crop.key in published]

    # Backtest (replay of the most recent walk-forward window) and live record (forecasts scored once the target day trades),
    # against persistence. The two are never mixed.
    @app.get("/api/performance/{crop}/{grade}")
    def performance(crop: Crop, grade: Grade):
        with closing(connect(db_path)) as db:
            active = db.execute("""SELECT r.metadata FROM active a JOIN runs r ON r.id=a.run_id
                WHERE a.crop=? AND a.grade=?""", (crop, grade)).fetchone()
            if active is None:
                raise HTTPException(404, "No published forecast; run the batch first")
            latest = db.execute("SELECT MAX(date) FROM prices WHERE crop=? AND grade=?", (crop, grade)).fetchone()[0]
            live = pd.read_sql("""SELECT l.as_of,l.horizon,l.target_date,l.model_key,l.price AS forecast,l.published,
                    b.price AS base,a.price AS actual FROM forecast_log l
                JOIN prices b ON b.crop=l.crop AND b.grade=l.grade AND b.date=l.as_of
                LEFT JOIN prices a ON a.crop=l.crop AND a.grade=l.grade AND a.date=l.target_date
                WHERE l.crop=? AND l.grade=?""", db, params=(crop, grade))
            backtest = pd.read_sql("""SELECT horizon,target_date,actual,prediction AS forecast,baseline AS base,trend,model_key
                FROM backtest WHERE crop=? AND grade=?""", db, params=(crop, grade))
            prices = pd.read_sql("SELECT date,price FROM prices WHERE crop=? AND grade=? ORDER BY date", db,
                                 params=(crop, grade))
            closed = closed_days(db)
        # As in training and the backtest, a near-closure day is neither a result nor part of the trend.
        live.loc[live["target_date"].isin(closed), "actual"] = None
        prices = prices[~prices["date"].isin(closed)]
        # Same trend as the backtest: the change over the seven observations before the as-of day.
        trend = dict(zip(prices["date"], prices["price"] - prices["price"].shift(7)))
        live["trend"] = live["as_of"].map(trend)
        return report(json.loads(active["metadata"])["blocks"], live, backtest, latest)

    @app.get("/api/runs/{crop}/{grade}")
    def runs(crop: Crop, grade: Grade, limit: int = Query(20, ge=1, le=100)):
        with closing(connect(db_path)) as db:
            rows = db.execute("SELECT id,as_of,metadata FROM runs WHERE crop=? AND grade=? ORDER BY id DESC LIMIT ?", (crop, grade, limit)).fetchall()
        return [{"run_id": r["id"], "as_of": r["as_of"],
                 "evaluation": json.loads(r["metadata"])["evaluation"]} for r in rows]

    return app

def app_factory():
    return create_app(Path(os.getenv("JUSTICK_STATE", "app-state")) / "justick.db")
