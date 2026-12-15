"""Pick the forecast to publish per series and horizon, and keep the choice in the MLflow registry.

Each horizon block (1–7, 14 and 28 days) is decided on its own, as the 2025 service used a
separate model per horizon. A candidate is publishable for a block only if its mean error
ratio to persistence (last observed price) over the block's horizons is below 1 on the pooled
walk-forward selection windows *and* on the most recent window, so a model that has lately
lost to persistence is not shown. Candidates are ranked on the selection windows; the current
champion stays unless a challenger is better by more than MARGIN.
"""
from __future__ import annotations

import math

import pandas as pd

PERSISTENCE = "persistence"
MARGIN = 0.02


def horizon_ratio(metadata: dict, horizon: int, part: str = "evaluation") -> float:
    """Model MAE divided by persistence MAE for one horizon; below 1 beats persistence.
    `part` is "evaluation" (selection windows) or "report" (the most recent window)."""
    e = next(e for e in metadata[part] if e["horizon_days"] == horizon)
    return e["model"]["mae"] / e["baseline"]["mae"] if e["baseline"]["mae"] else math.inf


def block_ratio(metadata: dict, block, part: str = "evaluation") -> float:
    """Mean of horizon_ratio over a block's horizons."""
    return sum(horizon_ratio(metadata, h, part) for h in block) / len(block)


def choose(scores: dict[str, float], recent: dict[str, float], champion: str | None,
           margin: float = MARGIN) -> tuple[str, str]:
    eligible = {key: score for key, score in scores.items() if score < 1 and recent[key] < 1}
    if not eligible:
        if any(score < 1 for score in scores.values()):
            return PERSISTENCE, "lost to persistence in the recent window"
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
        for h in metadata["horizons"] for d in [latest["date"] + pd.Timedelta(days=h)]
        if d.dayofweek != 6])  # no Sunday auctions, as in the model forecasts
    as_baseline = lambda rows: [{**e, "model": e["baseline"]} for e in rows]
    meta = {**metadata, "run_id": f"{metadata['run_id']}-persistence", "model": "Persistence",
            "model_key": PERSISTENCE, "model_params": {}, "evaluation": as_baseline(metadata["evaluation"]),
            "report": as_baseline(metadata["report"])}
    return meta, forecast


def _shown(score: float) -> float | None:
    return round(score, 4) if math.isfinite(score) else None


def combine(series: pd.DataFrame, metas: dict, forecasts: dict, decisions: dict) -> tuple[dict, pd.DataFrame]:
    """One publishable bundle where every horizon of block `label` comes from
    decisions[label] = (model key, reason, previous champion).

    Shared fields (dataset hash, cutoff, versions) are the same for every candidate of a series.
    A persistence block repeats the last observed price and reports persistence's own error.
    """
    base = next(iter(metas.values()))
    blocks = {"-".join(map(str, (b[0], b[-1]))) if len(b) > 1 else str(b[0]): b for b in base["blocks"]}
    persisted_meta, persisted = persistence_bundle(series, base)
    rows, evaluation, report, selection, horizon_models, explanations = [], [], [], {}, {}, {}
    for label, (decision, reason, champion) in decisions.items():
        block = blocks[label]
        chosen_rows = persisted if decision == PERSISTENCE else forecasts[decision]
        chosen = persisted_meta if decision == PERSISTENCE else metas[decision]
        rows.append(chosen_rows[chosen_rows["horizon_days"].isin(block)])
        evaluation += [e for e in chosen["evaluation"] if e["horizon_days"] in block]
        report += [e for e in chosen["report"] if e["horizon_days"] in block]
        horizon_models.update({str(h): decision for h in block})
        if decision != PERSISTENCE:
            explanations.update({str(h): e for h, e in metas[decision].get("explanations", {}).items() if int(h) in block})
        selection[label] = {
            "horizons": list(block),
            "candidates": {key: _shown(block_ratio(meta, block)) for key, meta in metas.items()},
            "recent": {key: _shown(block_ratio(meta, block, "report")) for key, meta in metas.items()},
            "decision": decision, "reason": reason, "previous_champion": champion,
            "mlflow_run_id": metas[decision].get("mlflow_run_id") if decision != PERSISTENCE else None}
    used = {d for d, _, _ in decisions.values()}
    names = {key: meta["model"] for key, meta in metas.items()} | {PERSISTENCE: "Persistence"}
    meta = {**base, "run_id": f"{base['run_id']}-selected", "model_key": "per-block",
            "model": " · ".join(f"{label}일 {names[d]}" for label, (d, _, _) in decisions.items()),
            "model_params": {key: metas[key]["model_params"] for key in used if key != PERSISTENCE},
            "horizon_models": horizon_models, "explanations": explanations,
            "evaluation": sorted(evaluation, key=lambda e: e["horizon_days"]),
            "report": sorted(report, key=lambda e: e["horizon_days"]), "selection": {"blocks": selection}}
    meta.pop("mlflow_run_id", None)
    return meta, pd.concat(rows, ignore_index=True).sort_values("horizon_days", ignore_index=True)


def registered_name(crop: str, grade: str, block: str) -> str:
    return f"justick-{crop}-{grade.lower()}-h{block}"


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
