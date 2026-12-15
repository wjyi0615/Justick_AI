"""Forecast record for performance monitoring.

The forecast log keeps every candidate's forecast and the persistence forecast for each
as-of day, with the published one marked, so live error can be measured once actual
prices arrive. The backtest keeps the published model's predictions in the walk-forward
report window, which model selection never sees. Both are scored the same way against
persistence (the last observed price) and a trend baseline for direction.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from app.backend.promotion import PERSISTENCE, persistence_bundle
from app.backend.store import LOG_COLUMNS
LOG_KEY = ["as_of", "crop", "grade", "horizon", "model_key"]
BACKTEST_COLUMNS = ["horizon", "origin_date", "target_date", "actual", "prediction", "baseline", "trend", "model_key"]
REPORT_FOLD = "report"


def _target(rows: pd.DataFrame) -> pd.Series:
    return pd.to_datetime(rows[["year", "month", "day"]]).dt.strftime("%Y-%m-%d")


def log_rows(series: pd.DataFrame, metas: dict, selected: dict) -> pd.DataFrame:
    """One row per horizon and forecaster (each candidate and persistence) for one series."""
    forecasts = {key: pd.read_csv(Path(meta["run_dir"]) / "forecast.csv") for key, meta in metas.items()}
    forecasts[PERSISTENCE] = persistence_bundle(series, next(iter(metas.values())))[1]
    published = {int(h): key for h, key in selected["horizon_models"].items()}
    frames = [pd.DataFrame({"horizon": rows["horizon_days"].astype(int), "target_date": _target(rows),
                            "model_key": key, "price": rows["avg_price"].astype(float)})
              for key, rows in forecasts.items()]
    rows = pd.concat(frames, ignore_index=True)
    rows["published"] = [int(published.get(h) == key) for h, key in zip(rows["horizon"], rows["model_key"])]
    # Lineage to the candidate's MLflow run; persistence and runs without MLflow have none.
    rows["mlflow_run_id"] = rows["model_key"].map({key: meta.get("mlflow_run_id", "") for key, meta in metas.items()}
                                                  ).fillna("")
    rows = rows.assign(as_of=selected["as_of"], crop=selected["crop"], grade=selected["grade"],
                       run_id=selected["run_id"])
    return rows[LOG_COLUMNS]


def merge_log(existing: pd.DataFrame | None, rows: pd.DataFrame) -> pd.DataFrame:
    """Append rows; a rerun on the same as-of day replaces that day's rows."""
    log = rows if existing is None else pd.concat([existing, rows], ignore_index=True)
    log = log.drop_duplicates(LOG_KEY, keep="last").assign(mlflow_run_id=lambda f: f["mlflow_run_id"].fillna(""))
    return log.sort_values(["as_of", "crop", "grade", "horizon", "model_key"], ignore_index=True)[LOG_COLUMNS]


def read_log(path: Path | None) -> pd.DataFrame | None:
    if not path or not path.exists():
        return None
    return pd.read_csv(path, dtype={"as_of": str, "target_date": str, "mlflow_run_id": str}, keep_default_na=False)


def backtest_rows(metas: dict, selected: dict) -> pd.DataFrame:
    """Report-window predictions of the published model per horizon; persistence where it is published."""
    holdouts = {}
    for key, meta in metas.items():
        rows = pd.read_csv(Path(meta["run_dir"]) / "holdout_predictions.csv")
        holdouts[key] = rows[rows["fold"] == REPORT_FOLD]
    any_holdout = next(iter(holdouts.values()))
    frames = []
    for horizon, key in selected["horizon_models"].items():
        source = any_holdout if key == PERSISTENCE else holdouts[key]
        rows = source[source["horizon_days"] == int(horizon)]
        if key == PERSISTENCE:
            rows = rows.assign(prediction=rows["baseline"])
        frames.append(rows.rename(columns={"horizon_days": "horizon"}).assign(model_key=key))
    return pd.concat(frames, ignore_index=True)[BACKTEST_COLUMNS]


def _hit_rate(moved: pd.DataFrame, call: pd.Series) -> float | None:
    return float((call * (moved["actual"] - moved["base"]) > 0).mean()) if len(moved) else None


def scores(pairs: pd.DataFrame, direction: bool = True) -> dict:
    """MAE against persistence for rows of forecast, actual and base (the as-of price).
    Direction is the share of moved prices whose direction the forecast got right;
    trend_direction is the same for "the last seven observations' change continues"."""
    if pairs.empty:
        return {"n": 0, "mae": None, "persistence_mae": None, "ratio": None, "direction": None,
                "trend_direction": None}
    mae = float((pairs["forecast"] - pairs["actual"]).abs().mean())
    base_mae = float((pairs["base"] - pairs["actual"]).abs().mean())
    moved = pairs[pairs["actual"] != pairs["base"]]
    trend = moved.dropna(subset=["trend"]) if "trend" in moved else moved.iloc[:0]
    return {"n": len(pairs), "mae": mae, "persistence_mae": base_mae,
            "ratio": mae / base_mae if base_mae else None,
            "direction": _hit_rate(moved, moved["forecast"] - moved["base"]) if direction else None,
            "trend_direction": _hit_rate(trend, trend["trend"]) if "trend" in moved else None}


def report(blocks, live: pd.DataFrame, backtest: pd.DataFrame, latest: str) -> dict:
    """Backtest and live scores per horizon block, kept apart.

    live: logged forecasts with `forecast`, `base` (price on the as-of day), `trend` (its change
    over the seven observations before) and `actual` (missing until the target day trades).
    backtest: the published model's report-window rows.
    """
    matured = live[live["actual"].notna()]
    published = live[live["published"] == 1]
    out = []
    for block in blocks:
        horizons = list(block)
        label = "-".join(map(str, (horizons[0], horizons[-1]))) if len(horizons) > 1 else str(horizons[0])
        mine = lambda frame: frame[frame["horizon"].isin(horizons)]
        tested = mine(backtest)
        model = tested["model_key"].iloc[0] if len(tested) else None
        shown = mine(matured[matured["published"] == 1])
        live_scores = scores(shown)
        live_scores["direction"] = scores(shown[shown["model_key"] != PERSISTENCE])["direction"]
        candidates = mine(matured[matured["model_key"] != PERSISTENCE])
        out.append({"block": label, "horizons": horizons,
                    "backtest": {**scores(tested, direction=model != PERSISTENCE), "model_key": model},
                    "live": live_scores,
                    "shadow": {key: scores(rows) for key, rows in candidates.groupby("model_key")}})
    pending = published[published["target_date"] > latest]
    recent = (published[published["actual"].notna()]
              .sort_values(["target_date", "as_of"], ascending=False).head(30))
    return {
        "blocks": out,
        "live": {"first_as_of": live["as_of"].min() if len(live) else None,
                 "matured": int(published["actual"].notna().sum()), "pending": len(pending),
                 "next_target": pending["target_date"].min() if len(pending) else None},
        "backtest_window": {"from": backtest["target_date"].min() if len(backtest) else None,
                            "to": backtest["target_date"].max() if len(backtest) else None},
        "recent": recent[["as_of", "target_date", "horizon", "model_key", "forecast", "actual", "base"]]
        .to_dict("records"),
        "backtest_series": {str(h): {"target_date": rows["target_date"].tolist(), "actual": rows["actual"].tolist(),
                                     "forecast": rows["forecast"].tolist()}
                            for h, rows in backtest.sort_values("target_date").groupby("horizon")},
    }
