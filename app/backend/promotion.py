"""Pick the forecast to publish per series and horizon, and keep the choice in the MLflow registry.

Each horizon (1, 7, 28 days) is decided on its own, as the 2025 service used a separate model
per horizon. A candidate is publishable for a horizon only if it beats persistence (last
observed price) there on the shared holdout. The current champion stays unless a challenger is
better by more than MARGIN.
"""
from __future__ import annotations

import math

import pandas as pd

PERSISTENCE = "persistence"
MARGIN = 0.02


def horizon_ratio(metadata: dict, horizon: int) -> float:
    """Model MAE divided by persistence MAE for one horizon; below 1 beats persistence."""
    e = next(e for e in metadata["evaluation"] if e["horizon_days"] == horizon)
    return e["model"]["mae"] / e["baseline"]["mae"] if e["baseline"]["mae"] else math.inf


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


def combine(series: pd.DataFrame, metas: dict, forecasts: dict, decisions: dict) -> tuple[dict, pd.DataFrame]:
    """One publishable bundle whose horizon h comes from decisions[h] = (model key, reason, previous champion).

    Shared fields (dataset hash, cutoff, versions) are the same for every candidate of a series.
    A persistence horizon repeats the last observed price and reports persistence's own error.
    """
    base = next(iter(metas.values()))
    persisted_meta, persisted = persistence_bundle(series, base)
    rows, evaluation, selection = [], [], {}
    for horizon, (decision, reason, champion) in decisions.items():
        if decision == PERSISTENCE:
            rows.append(persisted[persisted["horizon_days"] == horizon])
            evaluation.append(next(e for e in persisted_meta["evaluation"] if e["horizon_days"] == horizon))
        else:
            rows.append(forecasts[decision][forecasts[decision]["horizon_days"] == horizon])
            evaluation.append(next(e for e in metas[decision]["evaluation"] if e["horizon_days"] == horizon))
        scores = {key: horizon_ratio(meta, horizon) for key, meta in metas.items()}
        selection[str(horizon)] = {
            "candidates": {key: round(score, 4) if math.isfinite(score) else None for key, score in scores.items()},
            "decision": decision, "reason": reason, "previous_champion": champion,
            "mlflow_run_id": metas[decision].get("mlflow_run_id") if decision != PERSISTENCE else None}
    used = {d for d, _, _ in decisions.values()}
    names = {key: meta["model"] for key, meta in metas.items()} | {PERSISTENCE: "Persistence"}
    meta = {**base, "run_id": f"{base['run_id']}-selected", "model_key": "per-horizon",
            "model": " · ".join(f"{h}일 {names[d]}" for h, (d, _, _) in decisions.items()),
            "model_params": {key: metas[key]["model_params"] for key in used if key != PERSISTENCE},
            "horizon_models": {str(h): d for h, (d, _, _) in decisions.items()},
            "evaluation": evaluation, "selection": {"horizons": selection}}
    meta.pop("mlflow_run_id", None)
    return meta, pd.concat(rows, ignore_index=True)


def registered_name(crop: str, grade: str, horizon: int) -> str:
    return f"justick-{crop}-{grade.lower()}-h{horizon}"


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
