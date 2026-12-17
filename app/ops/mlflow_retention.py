"""Keep the MLflow tracking database small enough to copy on every run.

Each daily batch logs one parent run plus one child run per series, block and
model. Only a few of those children ever become a registered model version;
the rest are candidates that lost the comparison. Their metrics are what makes
the database grow, and nothing in the service reads them after the run.

This keeps:
  * every batch parent run (no ``mlflow.parentRunId`` tag), so the run history
    still shows when each batch ran and with which code and data commits;
  * every run a registered model version points to, so champions stay traceable;
  * every run younger than ``--keep-days``, so recent comparisons can be checked.

Everything else is deleted permanently and the file is vacuumed.

    python -m app.ops.mlflow_retention --db mlflow/mlflow.db --keep-days 7
"""
from __future__ import annotations

import argparse
import sqlite3
import time
from pathlib import Path


def prune_candidates(db: Path, keep_days: int, now_ms: int | None = None) -> list[str]:
    """Return the run ids that retention would delete."""
    now_ms = now_ms if now_ms is not None else int(time.time() * 1000)
    cutoff = now_ms - keep_days * 86_400_000
    with sqlite3.connect(db) as conn:
        rows = conn.execute(
            """
            SELECT r.run_uuid FROM runs r
            WHERE r.start_time < ?
              AND EXISTS (SELECT 1 FROM tags t
                          WHERE t.run_uuid = r.run_uuid AND t.key = 'mlflow.parentRunId')
              AND r.run_uuid NOT IN (SELECT run_id FROM model_versions WHERE run_id IS NOT NULL)
            ORDER BY r.start_time
            """,
            (cutoff,),
        ).fetchall()
    return [r[0] for r in rows]


def apply(db: Path, run_ids: list[str]) -> None:
    from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore

    uri = f"sqlite:///{db.resolve()}"
    store = SqlAlchemyStore(uri, default_artifact_root=str(db.parent / "artifacts"))
    # Same hard delete as `mlflow gc`, without touching artifact stores: these runs
    # log no artifacts, and their artifact_uri points at a long-gone runner.
    for run_id in run_ids:
        store.delete_run(run_id)
        store._hard_delete_run(run_id)
    store.engine.dispose()
    with sqlite3.connect(db) as conn:
        conn.execute("VACUUM")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--keep-days", type=int, default=7)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if not args.db.exists():
        print(f"{args.db} does not exist; nothing to prune")
        return
    before = args.db.stat().st_size
    run_ids = prune_candidates(args.db, args.keep_days)
    if args.dry_run:
        print(f"would delete {len(run_ids)} candidate runs older than {args.keep_days} days")
        return
    apply(args.db, run_ids)
    after = args.db.stat().st_size
    print(f"deleted {len(run_ids)} candidate runs older than {args.keep_days} days; "
          f"{before / 1e6:.1f}MB -> {after / 1e6:.1f}MB")


if __name__ == "__main__":
    main()
