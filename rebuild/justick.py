"""Offline, calendar-horizon forecasting for one crop and grade: evaluate, refit, record."""
from __future__ import annotations

import argparse
import json
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from rebuild.crops import BOTH, TRAINED
from rebuild.data import (ROOT, InsufficientData, load_series, make_examples, make_features, source_csv,
                          split_examples)
from rebuild.evaluate import BLOCKS, Windows, block_label, evaluation, parse_blocks
from rebuild.models import (MODEL_KEYS, SEED, explain, model_columns, model_factory, model_parameters,
                            runtime_versions, save_model)
from rebuild.record import code_sha256, git_state, log_mlflow, sha256, write_report


def run(crop: str, grade: str, source: Path, out: Path, windows: Windows = Windows(),
        blocks: tuple[tuple[int, ...], ...] = BLOCKS, as_of: str | None = None,
        mlflow_uri: str | None = None, model_key: str = MODEL_KEYS[0],
        mlflow_tags: dict | None = None, excluded_days: frozenset = frozenset()) -> Path:
    """`excluded_days` (near closures) are left out as origins, targets and inputs."""
    horizons = [h for block in blocks for h in block]
    if not horizons or any(h < 1 for h in horizons) or len(set(horizons)) != len(horizons):
        raise ValueError("Horizons must be positive and unique")
    estimator = model_factory(model_key)
    params = model_parameters(estimator)
    versions = runtime_versions(estimator)
    grade = grade.upper()
    digest = sha256(source)
    series = load_series(source, grade, as_of)
    if sha256(source) != digest:
        raise RuntimeError("Input file changed while reading")
    excluded = sorted(str(d.date()) for d in series["date"] if d in excluded_days)
    series = series[~series["date"].isin(excluded_days)].reset_index(drop=True)
    features = make_features(series)
    if features.empty:
        raise InsufficientData("Insufficient history for features")
    latest = series["date"].max()
    cutoffs = windows.cutoffs(latest)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    run_dir = out / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    evaluations, reports, future, preds, explanations = [], [], [], [], {}
    columns = model_columns(model_key)
    for block in blocks:
        label = block_label(block)
        samples = pd.concat([make_examples(series, features, h).assign(horizon=h) for h in block], ignore_index=True)
        tested, fitted = [], {}
        for fold, cutoff, end in cutoffs:
            train, test = split_examples(samples, cutoff, end)
            model = model_factory(model_key).fit(train[columns], train["actual"])
            prediction = np.maximum(0, model.predict(test[columns])) if len(test) else []
            tested.append(test.assign(prediction=prediction, fold=fold))
            fitted[fold] = (cutoff, train)
        test = pd.concat(tested, ignore_index=True)
        for h in block:
            select = test[(test["horizon"] == h) & (test["fold"] != "report")]
            report = test[(test["horizon"] == h) & (test["fold"] == "report")]
            if len(select) < 2 or len(report) < 2:
                raise InsufficientData(f"Insufficient test samples for {h}-day horizon: "
                                       f"selection={len(select)}, report={len(report)}")
            folds = [{"fold": fold, "cutoff": str(cutoff.date()),
                      "train_samples": int((train["horizon"] == h).sum()),
                      "train_last_target": str(train.loc[train["horizon"] == h, "target_date"].max().date()),
                      "test_samples": int(((test["fold"] == fold) & (test["horizon"] == h)).sum())}
                     for fold, (cutoff, train) in fitted.items() if fold != "report"]
            evaluations.append({
                "horizon_days": h, "block": label, "train_samples": folds[0]["train_samples"],
                "test_samples": len(select), "train_last_target": folds[0]["train_last_target"],
                "test_first_origin": str(select["origin_date"].min().date()), "folds": folds, **evaluation(select)})
            report_cutoff, report_train = fitted["report"]
            reports.append({
                "horizon_days": h, "block": label, "cutoff": str(report_cutoff.date()),
                "train_samples": int((report_train["horizon"] == h).sum()),
                "train_last_target": str(report_train.loc[report_train["horizon"] == h, "target_date"].max().date()),
                "test_samples": len(report), **evaluation(report)})
        preds.append(test[["origin_date", "target_date", "actual", "horizon", "prediction", "fold"]]
                     .rename(columns={"horizon": "horizon_days"})
                     .assign(baseline=test["price"].to_numpy(), trend=(test["price"] - test["lag7"]).to_numpy()))
        # Preserve the report-window model separately from the final, refitted forecast model.
        save_model(model, run_dir / f"evaluation_h{label}.joblib")
        final = model_factory(model_key).fit(samples[columns], samples["actual"])
        save_model(final, run_dir / f"forecast_h{label}.joblib")
        for h in block:
            target = latest + pd.Timedelta(days=h)
            if target.dayofweek == 6:  # Garak holds no auctions on Sundays; there is no price to forecast.
                continue
            origin = features.iloc[[-1]].assign(horizon=h)[columns]
            prediction = max(0.0, float(final.predict(origin)[0]))
            future.append({"year": target.year, "month": target.month, "day": target.day,
                           "avg_price": int(round(prediction)), "rate": grade, "horizon_days": h})
            reason = explain(final, origin)
            if reason:
                explanations[str(h)] = reason[0]
    forecasts = pd.DataFrame(future)
    forecasts.to_csv(run_dir / "forecast.csv", index=False)
    predictions = pd.concat(preds, ignore_index=True)
    predictions.to_csv(run_dir / "holdout_predictions.csv", index=False)
    metadata = {
        "run_id": run_id, "crop": crop, "grade": grade,
        "dataset": str(source), "dataset_sha256": digest, "git": git_state(),
        "training_code_sha256": code_sha256(),
        "source_rows_for_grade": len(series), "first_date": str(series["date"].min().date()),
        "as_of": str(latest.date()), "cutoff": str(cutoffs[0][1].date()), "report_cutoff": str(cutoffs[-1][1].date()),
        "windows": asdict(windows), "excluded_days": excluded,
        "folds": [{"fold": f, "cutoff": str(c.date()), "end": str(e.date())} for f, c, e in cutoffs],
        "horizons": horizons, "blocks": [list(b) for b in blocks], "features": columns, "seed": SEED,
        "model": {"LSTMForecaster": "LSTM"}.get(type(estimator).__name__, type(estimator).__name__), "model_key": model_key, "model_params": params,
        "versions": versions,
        "evaluation": evaluations, "report": reports, "explanations": explanations,
        "protocol": "walk-forward: per window, train target <= cutoff and test origin in (cutoff, end]; "
                    "evaluation pools the selection windows, report is the last window and is not used to select; "
                    "exact calendar date",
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
    p.add_argument("--crop", choices=TRAINED, default="cabbage")
    p.add_argument("--grade", choices=BOTH, default="HIGH")
    p.add_argument("--source", type=Path, help="Override historical CSV")
    p.add_argument("--out", type=Path, default=ROOT / "rebuild" / "runs")
    p.add_argument("--folds", type=int, default=Windows.folds, help="Walk-forward selection windows")
    p.add_argument("--fold-days", type=int, default=Windows.fold_days)
    p.add_argument("--report-days", type=int, default=Windows.report_days, help="Last window, kept out of selection")
    p.add_argument("--blocks", type=parse_blocks, default=BLOCKS, help="Horizon blocks, e.g. 1-7,14,28")
    p.add_argument("--as-of", help="Historical date YYYY-MM-DD")
    p.add_argument("--model", choices=MODEL_KEYS, default=MODEL_KEYS[0])
    p.add_argument("--mlflow-uri", help="Optional MLflow tracking URI; install extra requirements")
    args = p.parse_args()
    source = args.source or source_csv(args.crop)
    path = run(args.crop, args.grade, source, args.out, Windows(args.folds, args.fold_days, args.report_days),
               args.blocks, args.as_of, args.mlflow_uri, model_key=args.model)
    print(f"Run complete: {path}")
    print(f"Report: {path / 'report.html'}")


if __name__ == "__main__":
    main()