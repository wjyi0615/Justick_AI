"""Offline, calendar-horizon forecasting and experiment metadata for Justick."""
from __future__ import annotations

import argparse
import hashlib
import html
import importlib
import json
import math
import platform
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol, Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
CROPS = ("cabbage", "onion", "potato", "radish", "sweetpotato", "tomato")
GRADES = ("HIGH", "SPECIAL")
DATA_DIR = ROOT / "data" / "Data_250610"
FEATURES = ["price", "intake", "lag1", "lag7", "mean3", "std7", "sin_year", "cos_year", "weekday"]
SEED = 42


class InsufficientData(ValueError):
    """Too few observations to train and evaluate a series."""


def source_csv(crop: str, data_dir: Path = DATA_DIR) -> Path:
    return data_dir / f"{crop}_separated.csv"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_state() -> dict:
    def cmd(*args):
        try:
            return subprocess.check_output(
                ["git", "-C", str(ROOT), *args], text=True, stderr=subprocess.DEVNULL
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    status = cmd("status", "--porcelain", "--untracked-files=no")
    return {"commit": cmd("rev-parse", "HEAD"), "tracked_files_dirty": None if status is None else bool(status)}


def load_series(path: Path, grade: str, as_of: str | None = None) -> pd.DataFrame:
    data = pd.read_csv(path)
    required = {"year", "month", "day", "rate", "avg_price", "intake"}
    if missing := required - set(data.columns):
        raise ValueError(f"Missing columns: {sorted(missing)}")
    data = data[data["rate"].astype(str).str.strip().str.upper() == grade.upper()].copy()
    data["date"] = pd.to_datetime(data[["year", "month", "day"]], errors="raise")
    if as_of is not None:
        data = data[data["date"] <= pd.Timestamp(as_of)]
    data = data.sort_values("date").reset_index(drop=True)
    if data.empty or data["date"].duplicated().any():
        raise ValueError("Expected a nonempty series with unique dates per grade")
    for col in ("avg_price", "intake"):
        data[col] = pd.to_numeric(data[col], errors="raise")
        if not np.isfinite(data[col].to_numpy()).all():
            raise ValueError(f"Non-finite {col}")
    if (data["avg_price"] <= 0).any() or (data["intake"] < 0).any():
        raise ValueError("Expected positive prices and nonnegative intake")
    return data[["date", "avg_price", "intake"]]


def make_features(series: pd.DataFrame) -> pd.DataFrame:
    """All features are available at the close of the origin observation."""
    out = series.rename(columns={"avg_price": "price"}).copy()
    out["lag1"] = out["price"].shift(1)
    out["lag7"] = out["price"].shift(7)
    out["mean3"] = out["price"].rolling(3).mean()
    out["std7"] = out["price"].rolling(7).std()
    phase = 2 * np.pi * (out["date"].dt.dayofyear - 1) / 365.25
    out["sin_year"], out["cos_year"] = np.sin(phase), np.cos(phase)
    out["weekday"] = out["date"].dt.dayofweek
    return out.dropna(subset=FEATURES).reset_index(drop=True)


def make_examples(series: pd.DataFrame, features: pd.DataFrame, horizon: int) -> pd.DataFrame:
    if horizon < 1:
        raise ValueError("Horizon must be positive")
    x = features.rename(columns={"date": "origin_date"}).copy()
    x["target_date"] = x["origin_date"] + pd.Timedelta(days=horizon)
    y = series[["date", "avg_price"]].rename(columns={"date": "target_date", "avg_price": "actual"})
    # Do not silently shift to the next trading day when the target is missing.
    return x.merge(y, on="target_date", how="inner", validate="one_to_one").sort_values("origin_date")


def split_examples(examples: pd.DataFrame, cutoff: pd.Timestamp):
    # Training labels must be known by cutoff. Straddling samples are excluded.
    train = examples[examples["target_date"] <= cutoff]
    test = examples[examples["origin_date"] > cutoff]
    if len(train) < 30 or len(test) < 2:
        raise InsufficientData(f"Insufficient samples: train={len(train)}, test={len(test)}")
    return train, test


class ForecastModel(Protocol):
    """Tabular forecasting estimator contract; shared by every horizon."""
    def fit(self, X: pd.DataFrame, y: pd.Series) -> Any: ...
    def predict(self, X: pd.DataFrame) -> np.ndarray: ...
    def get_params(self, deep: bool = True) -> dict: ...


def _hist_gradient_boosting() -> ForecastModel:
    return HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=15,
                                         learning_rate=0.08, random_state=SEED)


def _xgboost() -> ForecastModel:
    try:
        from xgboost import XGBRegressor
    except ImportError as exc:
        raise RuntimeError("Install rebuild/requirements-xgboost.txt for XGBoost") from exc
    return XGBRegressor(n_estimators=160, max_depth=4, learning_rate=0.05,
                        objective="reg:squarederror", tree_method="hist",
                        random_state=SEED, n_jobs=2, subsample=1.0,
                        colsample_bytree=1.0, verbosity=0)


MODELS = {"hist-gradient-boosting": _hist_gradient_boosting, "xgboost": _xgboost}
MODEL_KEYS = tuple(MODELS)


def model_factory(model_key: str) -> ForecastModel:
    if model_key not in MODELS:
        raise ValueError(f"Unknown model: {model_key}")
    return MODELS[model_key]()


def save_model(model: ForecastModel, path: Path) -> None:
    joblib.dump(model, path)


def load_model(path: Path) -> ForecastModel:
    """Only load locally generated, trusted artifacts (pickle-based)."""
    return joblib.load(path)


def model_parameters(model: ForecastModel) -> dict:
    # XGBoost exposes NaN as the default missing-value sentinel; JSON must not
    # contain nonstandard NaN or Infinity literals.
    return {k: None if isinstance(v, (float, np.floating)) and not np.isfinite(v) else v
            for k, v in model.get_params().items()}


def runtime_versions(model: ForecastModel) -> dict:
    versions = {"python": platform.python_version(), "numpy": np.__version__,
                "pandas": pd.__version__, "sklearn": sklearn.__version__,
                "joblib": joblib.__version__}
    library = type(model).__module__.split(".")[0]
    versions[library] = importlib.import_module(library).__version__
    return versions


def metrics(y, pred) -> dict:
    return {"mae": float(mean_absolute_error(y, pred)),
            "rmse": float(math.sqrt(mean_squared_error(y, pred))),
            "r2": float(r2_score(y, pred)) if len(y) >= 2 and np.ptp(y) > 0 else None}


def write_report(run_dir: Path, metadata: dict, forecasts: pd.DataFrame, predictions: pd.DataFrame):
    rows = []
    for result in metadata["evaluation"]:
        for kind in ("baseline", "model"):
            rows.append({"horizon_days": result["horizon_days"], "method": metadata["model"] if kind == "model" else "persistence",
                         "train_samples": result["train_samples"], "test_samples": result["test_samples"],
                         **result[kind]})
    table = pd.DataFrame(rows).to_html(index=False, float_format=lambda x: f"{x:,.3f}", escape=True)
    forecast_table = forecasts.to_html(index=False, escape=True)
    charts = []
    for h, group in predictions.groupby("horizon_days"):
        # Plot at most the latest 90 target observations for a legible report.
        g = group.sort_values("target_date").tail(90)
        arrays = [g[c].to_numpy() for c in ("actual", "prediction", "baseline")]
        low, high = min(a.min() for a in arrays), max(a.max() for a in arrays)
        span = max(high - low, 1.0)
        n = len(g)
        def points(a):
            return " ".join(f"{45 + 690*i/max(n-1,1):.2f},{185 - 155*(v-low)/span:.2f}" for i, v in enumerate(a))
        lines = "".join(f'<polyline points="{points(a)}" fill="none" stroke="{color}" stroke-width="2"/>'
                        for a, color in zip(arrays, ("#26374a", "#d97706", "#8b95a5")))
        dates = g["target_date"].astype(str)
        charts.append(f'<h3>{int(h)}-day holdout forecast</h3><svg viewBox="0 0 780 220" role="img" '
                      f'aria-label="Actual, model and baseline prices"><path d="M45 20V185H735" '
                      f'fill="none" stroke="#cbd5e1"/>{lines}<text x="4" y="33" font-size="10">{high:,.0f}</text>'
                      f'<text x="4" y="185" font-size="10">{low:,.0f}</text><text x="45" y="205" font-size="11">{html.escape(dates.iloc[0])}</text>'
                      f'<text x="660" y="205" font-size="11">{html.escape(dates.iloc[-1])}</text></svg>')
    page = f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Justick — offline experiment</title><style>
body{{font:15px/1.6 system-ui,sans-serif;color:#243244;background:#f7f8fa;margin:0}}
main{{max-width:1000px;margin:32px auto;background:white;padding:32px;box-sizing:border-box}}
h1,h2,h3{{line-height:1.25}} table{{border-collapse:collapse;width:100%;font-size:13px}}
td,th{{border-bottom:1px solid #ddd;padding:8px;text-align:right}} th{{background:#f1f5f9}}
svg{{width:100%;height:auto}} .note{{color:#526175}} code{{overflow-wrap:anywhere}}
</style><main><h1>Justick | Reproducible ML experiment</h1>
<p>{html.escape(metadata['crop'])} · {html.escape(metadata['grade'])} · cutoff {metadata['cutoff']}</p>
<p class="note">Historical data only. Model is fixed during holdout; features use observations available at each origin. No live market forecast.</p>
<h2>Evaluation</h2>{table}<p>Lower MAE and RMSE are better. A model need not outperform the baseline.</p>
<p><span style="color:#26374a">Actual</span> · <span style="color:#d97706">Model</span> · <span style="color:#8b95a5">Last observed price</span></p>
{''.join(charts)}<h2>Forecast as of last historical observation</h2>{forecast_table}
<p class="note">Calendar target dates may be non-trading days; forecasts are experimental, not official quotations.</p>
<h2>Provenance</h2><p>Dataset SHA-256: <code>{metadata['dataset_sha256']}</code></p>
<p>Run: <code>{html.escape(metadata['run_id'])}</code></p></main></html>"""
    (run_dir / "report.html").write_text(page, encoding="utf-8")


def log_mlflow(uri: str, run_dir: Path, metadata: dict, tags: dict | None = None) -> str:
    """Log one series run to the tracking database only; nests under an active batch run.

    Returns the MLflow run ID.
    """
    import mlflow
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("justick-rebuild")
    with mlflow.start_run(run_name=metadata["run_id"], nested=mlflow.active_run() is not None) as tracked:
        mlflow.set_tags({**(tags or {}), "crop": metadata["crop"], "grade": metadata["grade"],
                         **{f"version.{lib}": v for lib, v in metadata["versions"].items()}})
        mlflow.log_params({"crop": metadata["crop"], "grade": metadata["grade"],
                           "cutoff": metadata["cutoff"], "dataset_sha256": metadata["dataset_sha256"],
                           "code_commit": metadata["git"]["commit"] or "unknown",
                           "training_code_sha256": metadata["training_code_sha256"],
                           "seed": SEED, "horizons": ",".join(map(str, metadata["horizons"])),
                           "model_key": metadata["model_key"],
                           "model_params": json.dumps(metadata["model_params"], sort_keys=True)})
        for e in metadata["evaluation"]:
            h = e["horizon_days"]
            mlflow.log_metrics({f"h{h}_train_samples": e["train_samples"], f"h{h}_test_samples": e["test_samples"]})
            for method in ("baseline", "model"):
                for key, value in e[method].items():
                    if value is not None:
                        mlflow.log_metric(f"h{h}_{method}_{key}", value)
        forecast = pd.read_csv(run_dir / "forecast.csv")
        mlflow.log_metrics({f"forecast_h{h}": float(v) for h, v in zip(forecast["horizon_days"], forecast["avg_price"])})
    return tracked.info.run_id


def run(crop: str, grade: str, source: Path, out: Path, holdout_days: int = 90,
        horizons: tuple[int, ...] = (1, 7, 28), as_of: str | None = None,
        mlflow_uri: str | None = None, model_key: str = MODEL_KEYS[0],
        mlflow_tags: dict | None = None) -> Path:
    if holdout_days < 1 or not horizons or any(h < 1 for h in horizons) or len(set(horizons)) != len(horizons):
        raise ValueError("Holdout and unique horizons must be positive")
    estimator = model_factory(model_key)
    params = model_parameters(estimator)
    versions = runtime_versions(estimator)
    grade = grade.upper()
    digest = sha256(source)
    series = load_series(source, grade, as_of)
    if sha256(source) != digest:
        raise RuntimeError("Input file changed while reading")
    features = make_features(series)
    if features.empty:
        raise InsufficientData("Insufficient history for features")
    latest = series["date"].max()
    cutoff = latest - pd.Timedelta(days=holdout_days)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    run_dir = out / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    evaluations, future, preds = [], [], []
    for h in horizons:
        samples = make_examples(series, features, h)
        train, test = split_examples(samples, cutoff)
        model = model_factory(model_key).fit(train[FEATURES], train["actual"])
        pred = np.maximum(0, model.predict(test[FEATURES]))
        evaluations.append({
            "horizon_days": h, "train_samples": len(train), "test_samples": len(test),
            "train_last_target": str(train["target_date"].max().date()),
            "test_first_origin": str(test["origin_date"].min().date()),
            "baseline": metrics(test["actual"], test["price"]),
            "model": metrics(test["actual"], pred),
        })
        preds.append(test[["origin_date", "target_date", "actual"]].assign(
            horizon_days=h, prediction=pred, baseline=test["price"].to_numpy()))
        # Preserve holdout model separately from the final, refitted forecast model.
        save_model(model, run_dir / f"evaluation_h{h}.joblib")
        final = model_factory(model_key).fit(samples[FEATURES], samples["actual"])
        save_model(final, run_dir / f"forecast_h{h}.joblib")
        prediction = max(0.0, float(final.predict(features.iloc[[-1]][FEATURES])[0]))
        target = latest + pd.Timedelta(days=h)
        future.append({"year": target.year, "month": target.month, "day": target.day,
                       "avg_price": int(round(prediction)), "rate": grade, "horizon_days": h})
    forecasts = pd.DataFrame(future)
    forecasts.to_csv(run_dir / "forecast.csv", index=False)
    predictions = pd.concat(preds, ignore_index=True)
    predictions.to_csv(run_dir / "holdout_predictions.csv", index=False)
    metadata = {
        "run_id": run_id, "crop": crop, "grade": grade,
        "dataset": str(source), "dataset_sha256": digest, "git": git_state(),
        "training_code_sha256": sha256(Path(__file__)),
        "source_rows_for_grade": len(series), "first_date": str(series["date"].min().date()),
        "as_of": str(latest.date()), "cutoff": str(cutoff.date()), "holdout_days": holdout_days,
        "horizons": list(horizons), "features": FEATURES, "seed": SEED,
        "model": type(estimator).__name__, "model_key": model_key, "model_params": params,
        "versions": versions,
        "evaluation": evaluations,
        "protocol": "fixed model; train target <= cutoff; test origin > cutoff; exact calendar date",
        "final_model": "refitted on all labeled examples available at as_of; not the holdout model",
    }
    write_report(run_dir, metadata, forecasts, predictions)
    metadata["artifacts_sha256"] = {p.name: sha256(p) for p in sorted(run_dir.iterdir()) if p.is_file()}
    if mlflow_uri:
        metadata["mlflow_run_id"] = log_mlflow(mlflow_uri, run_dir, metadata, mlflow_tags)
    (run_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return run_dir


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--crop", choices=CROPS, default="cabbage")
    p.add_argument("--grade", choices=GRADES, default="HIGH")
    p.add_argument("--source", type=Path, help="Override historical CSV")
    p.add_argument("--out", type=Path, default=ROOT / "rebuild" / "runs")
    p.add_argument("--holdout-days", type=int, default=90)
    p.add_argument("--horizons", type=int, nargs="+", default=[1, 7, 28])
    p.add_argument("--as-of", help="Historical date YYYY-MM-DD")
    p.add_argument("--model", choices=MODEL_KEYS, default=MODEL_KEYS[0])
    p.add_argument("--mlflow-uri", help="Optional MLflow tracking URI; install extra requirements")
    args = p.parse_args()
    source = args.source or source_csv(args.crop)
    path = run(args.crop, args.grade, source, args.out, args.holdout_days,
               tuple(args.horizons), args.as_of, args.mlflow_uri, model_key=args.model)
    print(f"Run complete: {path}")
    print(f"Report: {path / 'report.html'}")


if __name__ == "__main__":
    main()
