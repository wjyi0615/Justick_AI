"""Import local CSV snapshots, train, and publish to the demo database."""
import argparse
import json
import os
from pathlib import Path

import pandas as pd

from rebuild.justick import CROPS, load_series, run, sha256
from app.backend.store import publish

ROOT = Path(__file__).resolve().parents[2]

def batch(source_dir, state_dir, crops=CROPS, grades=("HIGH", "SPECIAL"), as_of=None):
    bundles = []
    for crop in crops:
        source = source_dir / f"{crop}_separated.csv"
        for grade in grades:
            run_dir = run(crop, grade, source, state_dir / "runs", as_of=as_of)
            meta = json.loads((run_dir / "metadata.json").read_text())
            series = load_series(source, grade, as_of)
            if sha256(source) != meta["dataset_sha256"]:
                raise RuntimeError("Source changed before publication")
            forecast = pd.read_csv(run_dir / "forecast.csv")
            bundles.append((series, meta, forecast))
    publish(state_dir / "justick.db", bundles)
    print(f"Published {len(bundles)} crop/grade series")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=ROOT / "data/Data_250610")
    parser.add_argument("--state-dir", type=Path, default=Path(os.getenv("JUSTICK_STATE", "app-state")))
    parser.add_argument("--crop", choices=CROPS, action="append")
    parser.add_argument("--grade", choices=("HIGH", "SPECIAL"), action="append")
    parser.add_argument("--as-of", help="Historical snapshot date YYYY-MM-DD")
    args = parser.parse_args()
    batch(args.source_dir, args.state_dir, args.crop or CROPS, args.grade or ("HIGH", "SPECIAL"), args.as_of)

if __name__ == "__main__":
    main()
