"""Market data: reading a crop/grade series, near-closure days, features and training examples."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from rebuild.crops import TRAINED

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "Data_250610"
FEATURES = ["price", "intake", "lag1", "lag7", "mean3", "std7", "sin_year", "cos_year", "weekday"]
# Sequence models (DLinear, LSTM) read the last WINDOW observed prices instead;
# w0 is the origin's price, w27 the price 27 observations earlier.
WINDOW = 28
WINDOW_COLUMNS = [f"w{i}" for i in range(WINDOW)]


class InsufficientData(ValueError):
    """Too few observations to train and evaluate a series."""


def source_csv(crop: str, data_dir: Path = DATA_DIR) -> Path:
    return data_dir / f"{crop}_separated.csv"


# A market day whose total intake over all crops is under this share of the median of the
# previous CLOSURE_WINDOW market days is a near closure: a handful of trades on a closed day.
CLOSURE_SHARE = 0.1
CLOSURE_WINDOW = 20


def closure_days(totals: pd.Series) -> frozenset[pd.Timestamp]:
    """Near closures in the market's total intake per day, each judged on earlier days only."""
    usual = totals.shift(1).rolling(CLOSURE_WINDOW, min_periods=5).median()
    return frozenset(totals.index[totals < CLOSURE_SHARE * usual])


def near_closures(data_dir: Path, crops=TRAINED) -> frozenset[pd.Timestamp]:
    """Near-closure days for the whole market.
    Their prices come from a few trades; training and forecasts leave them out."""
    frames = [pd.read_csv(source_csv(crop, data_dir), usecols=["year", "month", "day", "intake"])
              for crop in crops if source_csv(crop, data_dir).exists()]
    if not frames:
        return frozenset()
    data = pd.concat(frames, ignore_index=True)
    return closure_days(data.groupby(pd.to_datetime(data[["year", "month", "day"]]))["intake"].sum().sort_index())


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
