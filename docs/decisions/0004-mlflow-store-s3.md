# 0004 — Keep the MLflow store in S3, reached with a scoped IAM user key

Status: accepted, 2026-12-18

## Context

MLflow tracking lived in one SQLite file, `mlflow.db`, committed to the `mlflow-data` branch
after every run. On 2026-12-17 (measured): 35.1 MB, about 2.6 MB more per run, 992 runs of
which 919 are losing candidates no model version points to, and 34 copies already in the
branch history (86.9 MB packed). At two runs a day the file passes GitHub's 50 MB warning in
about a week, and every run pushes a whole new copy that git keeps forever.

Two problems, then: the file grows, and git is the wrong place for a file that is replaced
whole every run.

## Options considered

| Option | Why not (or why) |
| --- | --- |
| Keep the branch, prune runs | Fixes growth, not history: each run still adds a full copy to git |
| Actions artifacts or cache | Expire (artifacts at most 90 days, caches after 7 idle days); losing the registry silently is worse than a failed run |
| GitHub Release asset | No versioning or lifecycle; replacing an asset is delete + upload, so a failed upload loses the file |
| MLflow tracking server | Needs a server running all day, which the project dropped in favour of Actions + Pages |
| **S3 object + pruning** | Versioning and lifecycle built in, cost about 100 won a month, the workflow stays serverless |

## Decision

- `mlflow.db` lives at `s3://justick-mlflow-<account>-ap-southeast-2/mlflow/mlflow.db`
  (`infra/mlflow-store.yaml`, CloudFormation). Public access blocked, SSE, TLS only,
  versioning on, replaced versions expire after 30 days.
- Before each upload, `app/ops/mlflow_archive.py` moves child runs older than 7 days that no
  model version points to into a gzipped MLflow database, uploaded once as
  `mlflow/archive/YYYY-MM/DD-<run>-<attempt>.db.gz` and never replaced. Rows are counted on both
  sides before they leave the tracking database. Batch parent runs and every champion run stay
  in the daily file. Nothing is deleted: the first design deleted these runs, but they are the
  record of why one model beat another, and archiving costs about 30 MB a month (estimate).
- The workflow pulls the file at the start and pushes it after training. A missing object seeds
  once from `mlflow-data`; any other error fails the run, so an empty store never starts
  silently. Upload is refused unless `PRAGMA integrity_check` returns `ok`.

### Why an access key and not GitHub OIDC

OIDC was the first design: a role only `main` of this repo can assume, with no stored secret.
The AWS account is on the new free plan (credits, a project limited to one region), and
creating an IAM identity provider there needs the paid plan. The region limit is also why the
bucket is in Sydney rather than Seoul; latency does not matter for a 30 MB copy from GitHub's
runners.

Upgrading would lift both limits but turns on billing past the credits. For a store costing
cents, a free account with a narrow key was the better trade, so the key is scoped instead:

- one IAM user, `justick-mlflow-writer`, with `GetObject`/`PutObject` on `mlflow/*` and
  `ListBucket` on the bucket (needed so a missing object reads as 404, not 403);
- no `DeleteObject`: a leaked key can overwrite the file, and versioning keeps the last 30 days;
- the key exists only in the repository secrets `MLFLOW_AWS_ACCESS_KEY_ID` and
  `MLFLOW_AWS_SECRET_ACCESS_KEY`; it is created in the console by the owner, never in chat or git.

## Consequences

- The daily run depends on AWS credentials; a revoked or expired key fails the run and opens the
  `pipeline-failed` alert.
- Rotate the key every 90 days or on any suspicion: create a second key, update both secrets,
  run the workflow once, then delete the old key.
- Revisit OIDC if the account moves to the paid plan: add the provider and a role trusted for
  `repo:wjyi0615/Justick_AI:ref:refs/heads/main`, switch the workflow to `role-to-assume`, and
  delete the user.
- The `mlflow-data` branch stays until the S3 store has run for a while; deleting it is a
  separate, explicit step.
