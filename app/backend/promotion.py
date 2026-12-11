"""Pick the forecast to publish per series and keep the choice in the MLflow model registry.

A candidate is publishable only if it beats persistence (last observed price) on the shared
holdout. The current champion stays unless a challenger is better by more than MARGIN.
"""
from __future__ import annotations

import math

import pandas as pd

PERSISTENCE = "persistence"
MARGIN = 0.02


def relative_mae(metadata: dict) -> float:
    """Mean over horizons of model MAE divided by persistence MAE; below 1 beats persistence."""
    ratios = [e["model"]["mae"] / e["baseline"]["mae"] if e["baseline"]["mae"] else math.inf
              for e in metadata["evaluation"]]
    return sum(ratios) / len(ratios)


def choose(scores: dict[str, float], champion: str | None, margin: float = MARGIN) -> tuple[str, str]:
    eligible = {key: score for key, score in scores.items() if score < 1}
    if not eligible:
        return PERSISTENCE, "no candidate beat persistence"
    best = min(eligible, key=eligible.get)
    if champion in eligible and eligible[best] >= eligible[champion] * (1 - margin):
        return champion, "champion kept"
    return best, "promoted" if champion else "first selection"


def persistence_bundle(series: pd.DataFrame, metadata: dict) -> tuple[dict, pd.DataFrame]:
    """Publishable metadata and forecast that repeat the last observed price."""
    latest = series.iloc[-1]
    forecast = pd.DataFrame([
        {"year": d.year, "month": d.month, "day": d.day, "avg_price": int(round(latest["avg_price"])),
         "rate": metadata["grade"], "horizon_days": h}
        for h in metadata["horizons"] for d in [latest["date"] + pd.Timedelta(days=h)]])
    evaluation = [{**e, "model": e["baseline"]} for e in metadata["evaluation"]]
    meta = {**metadata, "run_id": f"{metadata['run_id']}-persistence", "model": "Persistence",
            "model_key": PERSISTENCE, "model_params": {}, "evaluation": evaluation}
    return meta, forecast


def registered_name(crop: str, grade: str) -> str:
    return f"justick-{crop}-{grade.lower()}"


def current_champion(client, name: str) -> str | None:
    from mlflow.exceptions import MlflowException
    try:
        return client.get_model_version_by_alias(name, "champion").tags.get("model_key")
    except MlflowException:
        return None


def record_champion(client, name: str, model_key: str, mlflow_run_id: str | None, tags: dict) -> str:
    """Register a new version for a changed champion and point the alias at it."""
    from mlflow.exceptions import MlflowException
    try:
        client.get_registered_model(name)
    except MlflowException:
        client.create_registered_model(name)
    version = client.create_model_version(name, source=f"justick://{model_key}", run_id=mlflow_run_id,
                                          tags={**tags, "model_key": model_key})
    client.set_registered_model_alias(name, "champion", version.version)
    return version.version
