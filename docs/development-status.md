# Development status — 2026-12-10

## Verified baseline

[PR #1](https://github.com/wjyi0615/Justick_AI/pull/1) merged into main as `020a7ba91cba6c84ab40872c833ac030e5bb6ed0`.
- [ML pipeline](https://github.com/wjyi0615/Justick_AI/actions/runs/48500342029), [model comparison](https://github.com/wjyi0615/Justick_AI/actions/runs/48500342054), and [integrated CI](https://github.com/wjyi0615/Justick_AI/actions/runs/48500342132) passed at PR head `439f526`.
- 12 crop/grade series, 36 evaluation combinations; 25/36 had lower MAE than persistence (not an accuracy percentage).
- Browser interactions and mobile layout passed. [Evidence artifact](https://github.com/wjyi0615/Justick_AI/actions/runs/48500342132/artifacts/16379522795).

## Current task

Move five original dated research directories unchanged under data/, archive the root notebook checkpoint, and move original PDFs to docs/presentations/. All 325 moved original blobs matched their prior Git object IDs. Remove root .DS_Store; update CLI, batch, tests, Docker and README. Legacy notebooks are archived, not execution-verified. New CI is required before merging this layout-only PR.

## Next steps

- Restore the original team frontend visual design and navigation using the current local API; label unavailable live, weather and retail data honestly. Preserve original team attribution.
- LSTM and DLinear adapters, EWC evaluation, verified MLflow integration, lineage, registry and serving. AI agents remain out of scope.
- Start each new branch from updated main; merge only after all CI checks pass.
- Main protection still requires owner settings (connector administration returned 403).

Known limits: historical replay only, no live crawler or original Spring/MySQL deployment; optional MLflow not yet execution-verified. No original checkpoint reproduction.

## Frontend restoration PR

Layout PR #2 merged as `2608d7adea758f1487382ebf574e3eb4a33c43a6`; [integrated CI](https://github.com/wjyi0615/Justick_AI/actions/runs/48501486422) and both model/pipeline CI passed. Current branch restores original frontend design and team assets with local API, preserves experiment evidence and excludes live weather/retail. New frontend CI must pass before merge. Sequence model work remains next after UI verification.
