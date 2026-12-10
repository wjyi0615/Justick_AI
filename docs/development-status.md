# Development status — 2026-12-10

## Verified baseline

[PR #1](https://github.com/wjyi0615/Justick_AI/pull/1) merged into main as `020a7ba91cba6c84ab40872c833ac030e5bb6ed0`.
- [ML pipeline](https://github.com/wjyi0615/Justick_AI/actions/runs/48500342029), [model comparison](https://github.com/wjyi0615/Justick_AI/actions/runs/48500342054), and [integrated CI](https://github.com/wjyi0615/Justick_AI/actions/runs/48500342132) passed at PR head `439f526`.
- 12 crop/grade series, 36 evaluation combinations; 25/36 had lower MAE than persistence (not an accuracy percentage).
- Browser interactions and mobile layout passed. [Evidence artifact](https://github.com/wjyi0615/Justick_AI/actions/runs/48500342132/artifacts/16379522795).

## Original React + Vite UI — merged

[PR #4](https://github.com/wjyi0615/Justick_AI/pull/4) merged into main as [`11b3d22`](https://github.com/wjyi0615/Justick_AI/commit/11b3d22eaadabed7f94b01c61eb839b9d6e23e0f) (squash, merge pinned to PR head `ff57bed`, base `2608d7a` = main at merge time, mergeable state clean). Restores the original team's styling, assets and font; see [frontend restoration](frontend-restoration.md).
- [Rebuild ML pipeline](https://github.com/wjyi0615/Justick_AI/actions/runs/48505021732), [model comparison](https://github.com/wjyi0615/Justick_AI/actions/runs/48505023926) and [integrated CI](https://github.com/wjyi0615/Justick_AI/actions/runs/48505026450) (backend, frontend, compose, Integration gate) passed at PR head `ff57bed`. [Evidence artifact](https://github.com/wjyi0615/Justick_AI/actions/runs/48505026450/artifacts/16383775630).
- Local check of `ff57bed`: 8 tests passed, 2 optional XGBoost tests skipped; Vite build passed; historical batch published all 12 crop/grade series.
- Eight images and the NotoSansKR font match original `Justick_front` commit `f2a2d37` byte for byte. Weather/retail unavailable labels and historical date notices intentionally differ from the original.
- Earlier approximate frontend [PR #3](https://github.com/wjyi0615/Justick_AI/pull/3) closed as superseded; branch `feat/original-frontend` kept.

## rebuild/ refactor — merged

[PR #6](https://github.com/wjyi0615/Justick_AI/pull/6) merged into main as [`8a5171b`](https://github.com/wjyi0615/Justick_AI/commit/8a5171b73007540af479ad776c55c09603192ad0) (squash, pinned to PR head `6079a28`, base `9b4841a`). Model keys live in one `MODELS` table; grades and the default data directory are defined once.
- [Rebuild ML pipeline](https://github.com/wjyi0615/Justick_AI/actions/runs/48531752545), [model comparison](https://github.com/wjyi0615/Justick_AI/actions/runs/48531752532) and [integrated CI](https://github.com/wjyi0615/Justick_AI/actions/runs/48531752438) passed at `6079a28`.
- Outputs matched main byte for byte for all 12 series, an XGBoost run, a model comparison and a batch publish, normalized for run IDs and code hashes. The equivalence script was not committed.

## Next steps

- Phase 2: the shared estimator contract and optional XGBoost comparison already exist in `rebuild/`. Next are LSTM and DLinear adapters and EWC evaluation. Verified MLflow integration, lineage, registry and serving follow. AI agents remain out of scope.
- Start each new branch from updated main; merge only after all CI checks pass.
- Main protection still requires owner settings (connector administration returned 403).

Known limits: historical replay only, no live crawler or original Spring/MySQL deployment; optional MLflow not yet execution-verified. No original checkpoint reproduction.
