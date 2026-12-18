#!/usr/bin/env bash
# usage: mlflow-store.sh pull DIR | mlflow-store.sh push DIR
# Moves DIR/mlflow.db to and from s3://$MLFLOW_BUCKET/mlflow/mlflow.db.
# push also uploads DIR/archive.db.gz, if present, as a new never-replaced object
# under mlflow/archive/, before the smaller tracking database replaces the old one.
set -euo pipefail
key="s3://$MLFLOW_BUCKET/mlflow/mlflow.db"
mkdir -p "$2"
db="$2/mlflow.db"
err=$(mktemp)
case "$1" in
  pull)
    if aws s3api head-object --bucket "$MLFLOW_BUCKET" --key mlflow/mlflow.db >/dev/null 2>"$err"; then
      aws s3 cp --only-show-errors "$key" "$db"
    elif grep -q '(404)' "$err" && git fetch --depth=1 origin mlflow-data 2>/dev/null; then
      # One-time migration from the old git branch; never start an empty store silently.
      git show FETCH_HEAD:mlflow.db > "$db"
      echo "seeded $db from the mlflow-data branch"
    else
      cat "$err" >&2
      exit 1
    fi
    ;;
  push)
    python -c 'import sqlite3, sys; assert sqlite3.connect(sys.argv[1]).execute("PRAGMA integrity_check").fetchone()[0] == "ok"' "$db"
    if [ -f "$2/archive.db.gz" ]; then
      aws s3 cp --only-show-errors "$2/archive.db.gz" \
        "s3://$MLFLOW_BUCKET/mlflow/archive/$(date -u +%Y-%m)/$(date -u +%d)-${GITHUB_RUN_ID:-local}-${GITHUB_RUN_ATTEMPT:-1}.db.gz"
    fi
    aws s3 cp --only-show-errors "$db" "$key"
    ls -l "$db" ;;
esac
