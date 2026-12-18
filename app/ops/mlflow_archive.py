"""Move old candidate runs out of the MLflow tracking database without losing them.

Each daily batch logs one parent run plus one child run per series, block and
model. Only a few children ever become a registered model version; the rest are
candidates that lost the comparison. They are kept, but not in the file every
workflow run downloads and uploads.

Stays in the tracking database:
  * every batch parent run (no ``mlflow.parentRunId`` tag);
  * every run a registered model version points to;
  * every run younger than ``--keep-days``.

Everything else is copied into a standalone MLflow database (same schema,
openable with ``mlflow ui``), checked row for row, and only then removed from
the tracking database. Both files are vacuumed; the archive is gzipped.

    python -m app.ops.mlflow_archive move --db mlflow/mlflow.db --out archive.db.gz
    python -m app.ops.mlflow_archive merge --out view.db archive/2026-12/*.db.gz
"""
from __future__ import annotations

import argparse
import gzip
import shutil
import sqlite3
import tempfile
import time
from contextlib import closing
from pathlib import Path

RUN_TABLES = ("metrics", "latest_metrics", "params", "tags", "runs")
# Tables that can reference a run but are unused here; moving a run with rows in
# them would leave those rows behind, so refuse instead.
OTHER_RUN_REFS = {
    "model_versions": "run_id",
    "logged_models": "source_run_id",
    "logged_model_metrics": "run_id",
    "assessments": "run_id",
    "issues": "source_run_id",
}


def _open(path: Path) -> closing[sqlite3.Connection]:
    # Autocommit, so VACUUM works; changes that must land together use BEGIN/COMMIT.
    return closing(sqlite3.connect(path, isolation_level=None))


def old_candidates(conn: sqlite3.Connection, keep_days: int, now_ms: int | None = None) -> list[str]:
    now_ms = now_ms if now_ms is not None else int(time.time() * 1000)
    rows = conn.execute(
        """
        SELECT r.run_uuid FROM runs r
        WHERE r.start_time < ?
          AND EXISTS (SELECT 1 FROM tags t
                      WHERE t.run_uuid = r.run_uuid AND t.key = 'mlflow.parentRunId')
          AND r.run_uuid NOT IN (SELECT run_id FROM model_versions WHERE run_id IS NOT NULL)
        ORDER BY r.start_time
        """,
        (now_ms - keep_days * 86_400_000,),
    ).fetchall()
    return [r[0] for r in rows]


def _counts(conn: sqlite3.Connection, schema: str = "main") -> dict[str, int]:
    return {t: conn.execute(f"SELECT count(*) FROM {schema}.{t} WHERE run_uuid IN "
                            "(SELECT id FROM temp.moving)").fetchone()[0] for t in RUN_TABLES}


def _mark(conn: sqlite3.Connection, run_ids: list[str]) -> None:
    conn.execute("CREATE TEMP TABLE IF NOT EXISTS moving (id TEXT PRIMARY KEY)")
    conn.execute("DELETE FROM temp.moving")
    conn.executemany("INSERT INTO temp.moving VALUES (?)", [(r,) for r in run_ids])


def move(db: Path, out: Path, keep_days: int, now_ms: int | None = None) -> int:
    """Write old candidate runs to ``out`` (gzipped) and remove them from ``db``."""
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "archive.db"
        with _open(db) as conn:
            run_ids = old_candidates(conn, keep_days, now_ms)
            if not run_ids:
                return 0
            _mark(conn, run_ids)
            for table, column in OTHER_RUN_REFS.items():
                if conn.execute(f"SELECT 1 FROM {table} WHERE {column} IN "
                                "(SELECT id FROM temp.moving) LIMIT 1").fetchone():
                    raise RuntimeError(f"{table} references a run to move; refusing")
            expected = _counts(conn)
            conn.execute("VACUUM INTO ?", (str(archive),))

        with _open(archive) as conn:
            _mark(conn, run_ids)
            conn.execute("BEGIN")
            for table in RUN_TABLES:
                conn.execute(f"DELETE FROM {table} WHERE run_uuid NOT IN (SELECT id FROM temp.moving)")
            conn.execute("DELETE FROM model_versions")
            conn.execute("DELETE FROM registered_model_aliases")
            conn.execute("DELETE FROM registered_model_tags")
            conn.execute("DELETE FROM model_version_tags")
            conn.execute("DELETE FROM registered_models")
            conn.execute("COMMIT")
            if _counts(conn) != expected:
                raise RuntimeError("archive does not match the runs it should hold")
            conn.execute("VACUUM")
        with archive.open("rb") as src, gzip.open(out, "wb", compresslevel=9) as dst:
            shutil.copyfileobj(src, dst)

    with _open(db) as conn:
        _mark(conn, run_ids)
        conn.execute("BEGIN")
        for table in RUN_TABLES:
            conn.execute(f"DELETE FROM {table} WHERE run_uuid IN (SELECT id FROM temp.moving)")
        conn.execute("COMMIT")
        conn.execute("VACUUM")
    return len(run_ids)


def merge(out: Path, archives: list[Path]) -> None:
    """Combine gzipped archives into one database for ``mlflow ui``."""
    with gzip.open(archives[0], "rb") as src, out.open("wb") as dst:
        shutil.copyfileobj(src, dst)
    with tempfile.TemporaryDirectory() as tmp, _open(out) as conn:
        for path in archives[1:]:
            part = Path(tmp) / "part.db"
            with gzip.open(path, "rb") as src, part.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            conn.execute("ATTACH ? AS part", (str(part),))
            conn.execute("BEGIN")
            conn.execute("INSERT OR IGNORE INTO experiments SELECT * FROM part.experiments")
            for table in reversed(RUN_TABLES):
                conn.execute(f"INSERT OR IGNORE INTO {table} SELECT * FROM part.{table}")
            conn.execute("COMMIT")
            conn.execute("DETACH part")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("move")
    m.add_argument("--db", type=Path, required=True)
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--keep-days", type=int, default=7)
    g = sub.add_parser("merge")
    g.add_argument("--out", type=Path, required=True)
    g.add_argument("archives", type=Path, nargs="+")
    args = parser.parse_args(argv)

    if args.cmd == "merge":
        merge(args.out, args.archives)
        print(f"merged {len(args.archives)} archives into {args.out}")
        return
    before = args.db.stat().st_size
    moved = move(args.db, args.out, args.keep_days)
    if moved:
        print(f"moved {moved} candidate runs older than {args.keep_days} days to {args.out} "
              f"({args.out.stat().st_size / 1e6:.1f}MB); {args.db} "
              f"{before / 1e6:.1f}MB -> {args.db.stat().st_size / 1e6:.1f}MB")
    else:
        print(f"no candidate runs older than {args.keep_days} days")


if __name__ == "__main__":
    main()
