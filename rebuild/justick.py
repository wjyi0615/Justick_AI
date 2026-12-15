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
from dataclasses import asdict, dataclass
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
# Sequence models (DLinear, LSTM) read the last WINDOW observed prices instead;
# w0 is the origin's price, w27 the price 27 observations earlier.
WINDOW = 28
WINDOW_COLUMNS = [f"w{i}" for i in range(WINDOW)]
SEED = 42
# Horizons are trained and published in blocks: one model per candidate covers every horizon
# in a block (the horizon is an input), and the gate picks one model per block, so the
# 1–7 day path comes from a single model instead of seven independent ones.
BLOCKS = ((1, 2, 3, 4, 5, 6, 7), (14,), (28,))


@dataclass(frozen=True)
class Windows:
    """Walk-forward evaluation on forecast origins: `folds` consecutive selection windows of
    `fold_days`, then a final `report_days` window that model selection never sees. Each
    window's model trains only on targets known at the window's start."""
    folds: int = 4
    fold_days: int = 30
    report_days: int = 60

    def cutoffs(self, latest: pd.Timestamp) -> list[tuple[str, pd.Timestamp, pd.Timestamp]]:
        if self.folds < 1 or self.fold_days < 1 or self.report_days < 1:
            raise ValueError("Windows must be positive")
        report = latest - pd.Timedelta(days=self.report_days)
        step = pd.Timedelta(days=self.fold_days)
        return [(f"select-{k + 1}", report - (self.folds - k) * step, report - (self.folds - k - 1) * step)
                for k in range(self.folds)] + [("report", report, latest)]


def block_label(block) -> str:
    return f"{block[0]}-{block[-1]}" if len(block) > 1 else str(block[0])


def parse_blocks(text: str) -> tuple[tuple[int, ...], ...]:
    """'1-7,14,28' -> ((1..7), (14,), (28,))."""
    blocks = []
    for part in text.split(","):
        first, _, last = part.partition("-")
        blocks.append(tuple(range(int(first), int(last or first) + 1)))
    return tuple(blocks)


class InsufficientData(ValueError):
    """Too few observations to train and evaluate a series."""


def source_csv(crop: str, data_dir: Path = DATA_DIR) -> Path:
    return data_dir / f"{crop}_separated.csv"


# A market day whose total intake over all crops is under this share of the median of the
# previous CLOSURE_WINDOW market days is a near closure: a handful of trades on a closed day.
CLOSURE_SHARE = 0.1
CLOSURE_WINDOW = 20


def near_closures(data_dir: Path, crops=CROPS) -> frozenset[pd.Timestamp]:
    """Near-closure days for the whole market, each judged on earlier days only.
    Their prices come from a few trades; training and forecasts leave them out."""
    frames = [pd.read_csv(source_csv(crop, data_dir), usecols=["year", "month", "day", "intake"])
              for crop in crops if source_csv(crop, data_dir).exists()]
    if not frames:
        return frozenset()
    data = pd.concat(frames, ignore_index=True)
    totals = data.groupby(pd.to_datetime(data[["year", "month", "day"]]))["intake"].sum().sort_index()
    usual = totals.shift(1).rolling(CLOSURE_WINDOW, min_periods=5).median()
    return frozenset(totals.index[totals < CLOSURE_SHARE * usual])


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
    for i in range(WINDOW):
        out[f"w{i}"] = out["price"].shift(i)
    return out.dropna(subset=FEATURES + WINDOW_COLUMNS).reset_index(drop=True)


def make_examples(series: pd.DataFrame, features: pd.DataFrame, horizon: int) -> pd.DataFrame:
    if horizon < 1:
        raise ValueError("Horizon must be positive")
    x = features.rename(columns={"date": "origin_date"}).copy()
    x["target_date"] = x["origin_date"] + pd.Timedelta(days=horizon)
    y = series[["date", "avg_price"]].rename(columns={"date": "target_date", "avg_price": "actual"})
    # Do not silently shift to the next trading day when the target is missing.
    return x.merge(y, on="target_date", how="inner", validate="one_to_one").sort_values("origin_date")


def split_examples(examples: pd.DataFrame, cutoff: pd.Timestamp, end: pd.Timestamp):
    # Training labels must be known by cutoff. Straddling samples are excluded.
    train = examples[examples["target_date"] <= cutoff]
    test = examples[(examples["origin_date"] > cutoff) & (examples["origin_date"] <= end)]
    if len(train) < 30:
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


def _windows(X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Price windows oldest→newest, scaled to returns from the origin price, plus that price.

    Scaling by the last price keeps the models comparable across crops and price levels
    and lets them predict a relative change rather than a level.
    """
    w = X[WINDOW_COLUMNS].to_numpy(dtype=float)[:, ::-1]
    last = w[:, -1]
    return w / last[:, None] - 1.0, last


class HorizonHeads:
    """For sequence models: one fitted head per value of the `horizon` column, if present.

    Tree models instead take `horizon` as an ordinary input and share one fit across a block.
    """

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        groups = X["horizon"].to_numpy() if "horizon" in X else np.zeros(len(X))
        self.heads_ = {}
        for h in np.unique(groups):
            mask = groups == h
            self.heads_[int(h)] = type(self)(**self._init_params())._fit_one(X[mask], y[mask])
        return self

    def predict(self, X):
        groups = X["horizon"].to_numpy() if "horizon" in X else np.zeros(len(X))
        out = np.empty(len(X))
        for h in np.unique(groups):
            mask = groups == h
            out[mask] = self.heads_[int(h)]._predict_one(X[mask])
        return out


class DLinear(HorizonHeads):
    """DLinear (Zeng et al., 2023) for one horizon: the window is split into a moving-average
    trend and the seasonal remainder, each mapped to the target by its own linear layer.

    With one output the two linear layers are fitted jointly as a ridge regression on the
    concatenated components, which is the same model without a training loop.
    """

    def __init__(self, kernel: int = 7, alpha: float = 1.0):
        self.kernel, self.alpha = kernel, alpha

    def _components(self, X):
        z, last = _windows(X)
        pad = self.kernel // 2
        padded = np.pad(z, ((0, 0), (pad, self.kernel - 1 - pad)), mode="edge")
        trend = np.lib.stride_tricks.sliding_window_view(padded, self.kernel, axis=1).mean(axis=2)
        return np.hstack([trend, z - trend]), last

    def _fit_one(self, X, y):
        from sklearn.linear_model import Ridge
        features, last = self._components(X)
        self.linear_ = Ridge(alpha=self.alpha).fit(features, np.asarray(y, dtype=float) / last - 1.0)
        return self

    def _predict_one(self, X):
        features, last = self._components(X)
        return last * (1.0 + self.linear_.predict(features))

    def _init_params(self) -> dict:
        return {"kernel": self.kernel, "alpha": self.alpha}

    def get_params(self, deep: bool = True) -> dict:
        return {**self._init_params(), "window": WINDOW}


class LSTMForecaster(HorizonHeads):
    """The 2025 service's network (2-layer LSTM, 64 hidden units, dropout 0.2, AdamW) for one
    horizon, trained from scratch on each run. EWC continual updates are not reproduced; see
    docs/decisions/0001-model-candidates.md.
    """

    def __init__(self, hidden: int = 64, layers: int = 2, dropout: float = 0.2, epochs: int = 30,
                 lr: float = 1e-3, batch_size: int = 64):
        self.hidden, self.layers, self.dropout = hidden, layers, dropout
        self.epochs, self.lr, self.batch_size = epochs, lr, batch_size

    def _net(self):
        import torch.nn as nn

        class Net(nn.Module):
            def __init__(self, hidden, layers, dropout):
                super().__init__()
                self.lstm = nn.LSTM(1, hidden, layers, dropout=dropout, batch_first=True)
                self.head = nn.Linear(hidden, 1)

            def forward(self, x):
                out, _ = self.lstm(x)
                return self.head(out[:, -1]).squeeze(-1)

        return Net(self.hidden, self.layers, self.dropout)

    def _fit_one(self, X, y):
        torch = _torch()
        torch.manual_seed(SEED)
        z, last = _windows(X)
        inputs = torch.tensor(z[..., None], dtype=torch.float32)
        target = torch.tensor(np.asarray(y, dtype=float) / last - 1.0, dtype=torch.float32)
        self.net_ = self._net()
        optimizer = torch.optim.AdamW(self.net_.parameters(), lr=self.lr)
        generator = torch.Generator().manual_seed(SEED)
        self.net_.train()
        for _ in range(self.epochs):
            for batch in torch.randperm(len(inputs), generator=generator).split(self.batch_size):
                optimizer.zero_grad()
                loss = torch.nn.functional.mse_loss(self.net_(inputs[batch]), target[batch])
                loss.backward()
                optimizer.step()
        self.net_.eval()
        return self

    def _predict_one(self, X):
        torch = _torch()
        z, last = _windows(X)
        with torch.no_grad():
            change = self.net_(torch.tensor(z[..., None], dtype=torch.float32)).numpy()
        return last * (1.0 + change.astype(float))

    def _init_params(self) -> dict:
        return {"hidden": self.hidden, "layers": self.layers, "dropout": self.dropout, "epochs": self.epochs,
                "lr": self.lr, "batch_size": self.batch_size}

    def get_params(self, deep: bool = True) -> dict:
        return {**self._init_params(), "window": WINDOW}

    # The network class is built lazily (torch is optional), so pickle weights, not the module.
    def __getstate__(self):
        state = {k: v for k, v in self.__dict__.items() if k != "net_"}
        if hasattr(self, "net_"):
            state["weights_"] = {k: v.detach().numpy().copy() for k, v in self.net_.state_dict().items()}
        return state

    def __setstate__(self, state):
        weights = state.pop("weights_", None)
        self.__dict__.update(state)
        if weights is not None:
            torch = _torch()
            self.net_ = self._net()
            self.net_.load_state_dict({k: torch.from_numpy(v) for k, v in weights.items()})
            self.net_.eval()


def _torch():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Install rebuild/requirements-torch.txt for the LSTM") from exc
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    return torch


# Each candidate with the columns it reads; the gate compares them on the same holdout.
MODELS = {
    "hist-gradient-boosting": (_hist_gradient_boosting, FEATURES),
    "xgboost": (_xgboost, FEATURES),
    "dlinear": (DLinear, WINDOW_COLUMNS),
    "lstm": (LSTMForecaster, WINDOW_COLUMNS),
}
MODEL_KEYS = tuple(MODELS)


def model_factory(model_key: str) -> ForecastModel:
    if model_key not in MODELS:
        raise ValueError(f"Unknown model: {model_key}")
    return MODELS[model_key][0]()


# Inputs grouped into what a reader can follow. Correlated inputs (today's price, lags,
# the 3-day mean) carry the same information, so their contributions are summed.
GROUPS = {"price": "level", "lag1": "level", "lag7": "level", "mean3": "level", "std7": "volatility",
          "intake": "intake", "sin_year": "season", "cos_year": "season", "weekday": "weekday",
          "horizon": "horizon"}


def explain(model, X: pd.DataFrame) -> list[dict] | None:
    """Additive contributions in won, per input group, for each row of X.

    Each row is {"method", "base", "groups"} with base + sum(groups) == the model's prediction
    (before clipping at 0). Tree models use exact Tree SHAP, where base is the average
    prediction over the training data. DLinear is linear, so its terms are exact: base is
    today's price (plus the intercept) and the groups are the trend and seasonal heads.
    The LSTM has no explanation.
    """
    if isinstance(model, LSTMForecaster):
        return None
    if isinstance(model, DLinear):
        out = []
        for i in range(len(X)):
            row = X.iloc[[i]]
            head = model.heads_[int(row["horizon"].iloc[0]) if "horizon" in row else 0]
            features, last = head._components(row)
            coef, half = head.linear_.coef_, len(WINDOW_COLUMNS)
            out.append({"method": "linear", "base": float(last[0] * (1 + head.linear_.intercept_)),
                        "groups": {"trend": float(last[0] * features[0, :half] @ coef[:half]),
                                   "seasonal": float(last[0] * features[0, half:] @ coef[half:])}})
        return out
    import shap
    explainer = shap.TreeExplainer(model)
    values = np.asarray(explainer.shap_values(X))
    base = float(np.ravel(explainer.expected_value)[0])
    out = []
    for row in values:
        groups: dict[str, float] = {}
        for column, value in zip(X.columns, row):
            groups[GROUPS[column]] = groups.get(GROUPS[column], 0.0) + float(value)
        out.append({"method": "tree-shap", "base": base, "groups": groups})
    return out


def model_columns(model_key: str) -> list[str]:
    return MODELS[model_key][1] + ["horizon"]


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
    library = {"LSTMForecaster": "torch", "DLinear": "sklearn"}.get(type(model).__name__,
                                                                  type(model).__module__.split(".")[0])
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


def _evaluation(rows: pd.DataFrame) -> dict:
    return {"baseline": metrics(rows["actual"], rows["price"]), "model": metrics(rows["actual"], rows["prediction"])}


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
                "test_first_origin": str(select["origin_date"].min().date()), "folds": folds, **_evaluation(select)})
            report_cutoff, report_train = fitted["report"]
            reports.append({
                "horizon_days": h, "block": label, "cutoff": str(report_cutoff.date()),
                "train_samples": int((report_train["horizon"] == h).sum()),
                "train_last_target": str(report_train.loc[report_train["horizon"] == h, "target_date"].max().date()),
                "test_samples": len(report), **_evaluation(report)})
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
        "training_code_sha256": sha256(Path(__file__)),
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
    p.add_argument("--crop", choices=CROPS, default="cabbage")
    p.add_argument("--grade", choices=GRADES, default="HIGH")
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
