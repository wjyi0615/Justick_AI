"""Walk-forward evaluation: windows, horizon blocks and error metrics."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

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



def metrics(y, pred) -> dict:
    return {"mae": float(mean_absolute_error(y, pred)),
            "rmse": float(math.sqrt(mean_squared_error(y, pred))),
            "r2": float(r2_score(y, pred)) if len(y) >= 2 and np.ptp(y) > 0 else None}


def evaluation(rows: pd.DataFrame) -> dict:
    return {"baseline": metrics(rows["actual"], rows["price"]), "model": metrics(rows["actual"], rows["prediction"])}
