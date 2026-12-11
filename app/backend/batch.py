"""Import local CSV snapshots, train, and publish to the demo database."""
import argparse
import json
import os
from pathlib import Path

import pandas as pd

from rebuild.justick import CROPS, DATA_DIR, GRADES, InsufficientData, load_series, run, sha256, source_csv
from app.backend.store import publish

def batch(source_dir, state_dir, crops=CROPS, grades=GRADES, as_of=None):
    bundles, skipped = [], []
    for crop in crops:
        source = source_csv(crop, source_dir)
        for grade in grades:
            try:
                run_dir = run(crop, grade, source, state_dir / "runs", as_of=as_of)
            except InsufficientData as exc:
                skipped.append(f"{crop}/{grade}: {exc}")
                continue
            meta = json.loads((run_dir / "metadata.json").read_text())
            series = load_series(source, grade, as_of)
            if sha256(source) != meta["dataset_sha256"]:
                raise RuntimeError("Source changed before publication")
            forecast = pd.read_csv(run_dir / "forecast.csv")
            bundles.append((series, meta, forecast))
    if not bundles:
        raise InsufficientData("No series had enough data: " + "; ".join(skipped))
    publish(state_dir / "justick.db", bundles)
    print(f"Published {len(bundles)} crop/grade series")
    for line in skipped:
        print(f"Skipped {line}")
    return skipped

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--state-dir", type=Path, default=Path(os.getenv("JUSTICK_STATE", "app-state")))
    parser.add_argument("--crop", choices=CROPS, action="append")
    parser.add_argument("--grade", choices=GRADES, action="append")
    parser.add_argument("--as-of", help="Historical snapshot date YYYY-MM-DD")
    args = parser.parse_args()
    batch(args.source_dir, args.state_dir, args.crop or CROPS, args.grade or GRADES, args.as_of)

if __name__ == "__main__":
    main()
