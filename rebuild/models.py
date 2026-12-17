"""Forecast models: the candidates the gate compares, their explanations and provenance."""
from __future__ import annotations

import importlib
import platform
from pathlib import Path
from typing import Any, Protocol

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor

from rebuild.data import FEATURES, WINDOW, WINDOW_COLUMNS

SEED = 42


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
