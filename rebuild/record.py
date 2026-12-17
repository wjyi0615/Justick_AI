"""Run records: code and data hashes, the HTML report and MLflow logging."""
from __future__ import annotations

import hashlib
import html
import json
import subprocess
from pathlib import Path

import pandas as pd

from rebuild.data import ROOT
from rebuild.models import SEED

# Every file whose change can change a forecast; their combined hash identifies the training code.
TRAINING_CODE = ("crops.py", "data.py", "models.py", "evaluate.py", "record.py", "justick.py")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code_sha256() -> str:
    digest = hashlib.sha256()
    for name in TRAINING_CODE:
        digest.update((Path(__file__).parent / name).read_bytes())
    return digest.hexdigest()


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
                           "cutoff": metadata["cutoff"], "report_cutoff": metadata["report_cutoff"],
                           "windows": json.dumps(metadata["windows"], sort_keys=True),
                           "excluded_days": len(metadata["excluded_days"]),
                           "dataset_sha256": metadata["dataset_sha256"],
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
        for r in metadata["report"]:
            h = r["horizon_days"]
            mlflow.log_metrics({f"h{h}_report_test_samples": r["test_samples"],
                                **{f"h{h}_report_{method}_mae": r[method]["mae"] for method in ("baseline", "model")}})
    return tracked.info.run_id
