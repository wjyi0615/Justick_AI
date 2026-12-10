# Development status — 2026-12-10

## Verified baseline

[PR #1](https://github.com/wjyi0615/Justick_AI/pull/1) merged into main as `020a7ba91cba6c84ab40872c833ac030e5bb6ed0`.
- [ML pipeline](https://github.com/wjyi0615/Justick_AI/actions/runs/48500342029), [model comparison](https://github.com/wjyi0615/Justick_AI/actions/runs/48500342054), and [integrated CI](https://github.com/wjyi0615/Justick_AI/actions/runs/48500342132) passed at PR head `439f526`.
- 12 crop/grade series, 36 evaluation combinations; 25/36 had lower MAE than persistence (not an accuracy percentage).
- Browser interactions and mobile layout passed. [Evidence artifact](https://github.com/wjyi0615/Justick_AI/actions/runs/48500342132/artifacts/16379522795).

## Current task — original React + Vite UI

Implemented on fresh branch `codex/original-react-vite` from main `2608d7adea758f1487382ebf574e3eb4a33c43a6`. Restores the original team's actual styling, assets and font instead of the approximate layout in the still-open PR #3. See [frontend restoration](frontend-restoration.md).

Verified locally on 2026-12-10:
- Production Vite build passed, including lazy-loaded detail/chart code.
- Backend/ML tests: 8 passed, 2 optional XGBoost tests skipped (the dedicated comparison CI installs XGBoost).
- Historical batch published all 12 crop/grade series.
- Real API + Playwright verification passed on desktop and mobile: search, grades, card modes, period changes, reload/back navigation, experiment metadata, failure/retry, empty and invalid routes, no browser exceptions or horizontal document overflow.
- Eight images and the NotoSansKR font match original `Justick_front` commit `f2a2d37b2ba0b5f41f856779318c5d165fc1bc1e` byte for byte. Font license bundled.
- Original and integrated UI rendered at the same 1440px viewport for visual comparison. Weather/retail unavailable labels and historical date notices intentionally differ.

Implementation and local verification commit: [`1182b1f`](https://github.com/wjyi0615/Justick_AI/commit/1182b1f0b8f23e5137659a95194b4aa45f650393). [PR #4](https://github.com/wjyi0615/Justick_AI/pull/4) records the current CI/merge state and exact workflow run links. Check its latest head before continuing; PR #3's checks do not verify this implementation. Docker Compose is covered by PR CI; local verification used Vite plus FastAPI.

## Next steps

- Start subsequent work from the main commit containing PR #4 after all required checks pass. The earlier approximate frontend PR #3 should not be applied over this implementation.
- LSTM and DLinear adapters, EWC evaluation, verified MLflow integration, lineage, registry and serving. AI agents remain out of scope.
- Start each new branch from updated main; merge only after all CI checks pass.
- Main protection still requires owner settings (connector administration returned 403).

Known limits: historical replay only, no live crawler or original Spring/MySQL deployment; optional MLflow not yet execution-verified. No original checkpoint reproduction.
