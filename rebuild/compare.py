"""Compare estimators on identical historical examples, without choosing a winner."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import pandas as pd

from dataclasses import asdict

from rebuild.crops import BOTH, TRAINED
from rebuild.data import source_csv
from rebuild.evaluate import Windows
from rebuild.models import MODEL_KEYS
from rebuild.record import sha256
from rebuild.justick import run


def compare(crop: str, grade: str, source: Path, out: Path,
            model_keys: tuple[str, ...] = MODEL_KEYS, windows: Windows = Windows(),
            as_of: str | None = None) -> Path:
    if len(model_keys) < 2 or len(set(model_keys)) != len(model_keys):
        raise ValueError("Choose at least two distinct models")
    out.mkdir(parents=True, exist_ok=False)
    input_hash = sha256(source)
    rows, runs = [], []
    reference = None
    for key in model_keys:
        path = run(crop, grade, source, out / "runs", windows=windows,
                   as_of=as_of, model_key=key)
        meta = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        if meta["dataset_sha256"] != input_hash:
            raise RuntimeError("Input dataset changed during comparison")
        observed = pd.read_csv(path / "holdout_predictions.csv")
        aligned = observed[["horizon_days", "fold", "origin_date", "target_date", "actual", "baseline"]]
        if reference is None:
            reference = aligned
        else:
            pd.testing.assert_frame_equal(reference, aligned, check_exact=True)
        runs.append({"model_key": key, "run_id": meta["run_id"],
                     "metadata": str(path.relative_to(out) / "metadata.json"),
                     "training_code_sha256": meta["training_code_sha256"]})
        for e in meta["evaluation"]:
            rows.append({"crop": crop, "grade": meta["grade"], "model_key": key,
                         "run_id": meta["run_id"], "horizon_days": e["horizon_days"],
                         "train_samples": e["train_samples"], "test_samples": e["test_samples"],
                         **{f"baseline_{k}": v for k, v in e["baseline"].items()},
                         **{f"model_{k}": v for k, v in e["model"].items()}})
    table = pd.DataFrame(rows)
    table.to_csv(out / "comparison.csv", index=False)
    (out / "comparison.json").write_text(json.dumps({
        "crop": crop, "grade": grade.upper(), "dataset_sha256": input_hash,
        "windows": asdict(windows), "as_of_requested": as_of,
        "runs": runs, "protocol": "identical walk-forward examples; no model promotion",
    }, indent=2, allow_nan=False), encoding="utf-8")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--crop", choices=TRAINED, default="cabbage")
    p.add_argument("--grade", choices=BOTH, default="HIGH")
    p.add_argument("--source", type=Path)
    p.add_argument("--out", type=Path, required=True, help="New output directory")
    p.add_argument("--models", choices=MODEL_KEYS, nargs="+", default=list(MODEL_KEYS))
    p.add_argument("--folds", type=int, default=Windows.folds)
    p.add_argument("--fold-days", type=int, default=Windows.fold_days)
    p.add_argument("--report-days", type=int, default=Windows.report_days)
    p.add_argument("--as-of")
    args = p.parse_args()
    path = compare(args.crop, args.grade,
                   args.source or source_csv(args.crop),
                   args.out, tuple(args.models), Windows(args.folds, args.fold_days, args.report_days), args.as_of)
    print((path / "comparison.csv").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
