# Development status — 2026-12-12

## Verified baseline

[PR #1](https://github.com/wjyi0615/nongsan-forecast/pull/1) merged into main as `020a7ba91cba6c84ab40872c833ac030e5bb6ed0`.
- [ML pipeline](https://github.com/wjyi0615/nongsan-forecast/actions/runs/48500342029), [model comparison](https://github.com/wjyi0615/nongsan-forecast/actions/runs/48500342054), and [integrated CI](https://github.com/wjyi0615/nongsan-forecast/actions/runs/48500342132) passed at PR head `439f526`.
- 12 crop/grade series, 36 evaluation combinations; 25/36 had lower MAE than persistence (not an accuracy percentage).
- Browser interactions and mobile layout passed. [Evidence artifact](https://github.com/wjyi0615/nongsan-forecast/actions/runs/48500342132/artifacts/16379522795).

## Original React + Vite UI — merged

[PR #4](https://github.com/wjyi0615/nongsan-forecast/pull/4) merged into main as [`11b3d22`](https://github.com/wjyi0615/nongsan-forecast/commit/11b3d22eaadabed7f94b01c61eb839b9d6e23e0f) (squash, merge pinned to PR head `ff57bed`, base `2608d7a` = main at merge time, mergeable state clean). Restores the original team's styling, assets and font; see [frontend restoration](frontend-restoration.md).
- [Rebuild ML pipeline](https://github.com/wjyi0615/nongsan-forecast/actions/runs/48505021732), [model comparison](https://github.com/wjyi0615/nongsan-forecast/actions/runs/48505023926) and [integrated CI](https://github.com/wjyi0615/nongsan-forecast/actions/runs/48505026450) (backend, frontend, compose, Integration gate) passed at PR head `ff57bed`. [Evidence artifact](https://github.com/wjyi0615/nongsan-forecast/actions/runs/48505026450/artifacts/16383775630).
- Local check of `ff57bed`: 8 tests passed, 2 optional XGBoost tests skipped; Vite build passed; historical batch published all 12 crop/grade series.
- Eight images and the NotoSansKR font match original `Justick_front` commit `f2a2d37` byte for byte. Weather/retail unavailable labels and historical date notices intentionally differ from the original.
- Earlier approximate frontend [PR #3](https://github.com/wjyi0615/nongsan-forecast/pull/3) closed as superseded; branch `feat/original-frontend` kept.

## rebuild/ refactor — merged

[PR #6](https://github.com/wjyi0615/nongsan-forecast/pull/6) merged into main as [`8a5171b`](https://github.com/wjyi0615/nongsan-forecast/commit/8a5171b73007540af479ad776c55c09603192ad0) (squash, pinned to PR head `6079a28`, base `9b4841a`). Model keys live in one `MODELS` table; grades and the default data directory are defined once.
- [Rebuild ML pipeline](https://github.com/wjyi0615/nongsan-forecast/actions/runs/48531752545), [model comparison](https://github.com/wjyi0615/nongsan-forecast/actions/runs/48531752532) and [integrated CI](https://github.com/wjyi0615/nongsan-forecast/actions/runs/48531752438) passed at `6079a28`.
- Outputs matched main byte for byte for all 12 series, an XGBoost run, a model comparison and a batch publish, normalized for run IDs and code hashes. The equivalence script was not committed.

## Live data, daily site, MLflow and promotion — merged

All merged by squash, pinned to the PR head, after the 6 checks (test, compare, backend, frontend, compose, Integration gate) passed.

| PR | Commit | Change |
| --- | --- | --- |
| [#8](https://github.com/wjyi0615/nongsan-forecast/pull/8) | `fd48f34` | `AGENTS.md`: pstack working style and multi-agent rules |
| [#9](https://github.com/wjyi0615/nongsan-forecast/pull/9) | `28690cd` | katSale API ingestion (Garak, 6 crops, special/high) |
| [#10](https://github.com/wjyi0615/nongsan-forecast/pull/10) | `8f88cd5` | Daily workflow: ingest, train, static export, GitHub Pages |
| [#11](https://github.com/wjyi0615/nongsan-forecast/pull/11) | `bf692b2` | Resume ingestion from stored days; no deploy with a gap |
| [#12](https://github.com/wjyi0615/nongsan-forecast/pull/12) | `fa68121` | Retry transport errors and 5xx |
| [#13](https://github.com/wjyi0615/nongsan-forecast/pull/13) | `b7a3e46` | Exclude settlement corrections (negative prices) |
| [#14](https://github.com/wjyi0615/nongsan-forecast/pull/14) | `a5643cd` | Skip series too sparse to evaluate |
| [#15](https://github.com/wjyi0615/nongsan-forecast/pull/15) | `ab56f5a` | Second schedule at 12:31 KST |
| [#16](https://github.com/wjyi0615/nongsan-forecast/pull/16) | `491202d` | Forecasts on weekly and monthly charts |
| [#17](https://github.com/wjyi0615/nongsan-forecast/pull/17) | `5eda9f3` | Onion shown as special grade only |
| [#18](https://github.com/wjyi0615/nongsan-forecast/pull/18) | `46af763` | MLflow tracking (SQLite on `mlflow-data`) |
| [#19](https://github.com/wjyi0615/nongsan-forecast/pull/19) | `bbafc2a` | Promotion gate and registry `champion` alias |

Latest verified deploy: [run 48812490184](https://github.com/wjyi0615/nongsan-forecast/actions/runs/48812490184) at `fe6f2ee` (2022–2024 backfill), site https://wjyi0615.github.io/nongsan-forecast/

- 11 of 12 series published; onion/HIGH skipped (2 trading days in the latest 90 days).
- h7: in 8 of 11 series at least one candidate has lower MAE than persistence (6 of 11 before the backfill).
- Champions: XGBoost 6 (cabbage H, potato H/S, radish H/S, sweet potato H), HGB 2 (cabbage S, onion S), persistence 3 (sweet potato S, tomato H/S). The backfill promoted only cabbage H (score 1.050 → 0.947); other changes stayed within the 2% margin or above 1.
- Training samples (h1) grew from about 1,410 to 2,170 for most series. Scores improved for potato S (0.946 → 0.844) and onion S (0.986 → 0.821), and worsened for radish S (0.867 → 0.946) and both tomato grades.
- Batch with two candidates: about 27 s locally. `mlflow.db` 1.2–1.4 MB; a simulated 30 days of runs grew `.git` by about 1.8 MB.
- Local tests: 26 passed.

## Data state

`market-data` holds 2018-01-03 to 2026-12-10 without gaps. 2022–2024 adds 909–916 rows per series, except radish HIGH (671) and onion HIGH (327). Onion HIGH is still skipped: its latest 90 days have no test samples. katSale values differ from the 2025 NongNet snapshot in `data/Data_250610`, so the two sources are not mixed.

## Next steps

- Scheduled runs are unreliable: 12/11 had one run at 20:02 KST (no 06:31 run), and no scheduled run had started on 12/12 by 19:30 KST. Consider an external trigger.
- A PyTorch sequence model as a third candidate through the same gate.
- Alerts on failed runs and stale data; run and promotion history on the site.
- Start each new branch from updated main; merge only after all CI checks pass.
- Main protection still requires owner settings (connector administration returned 403).

Known limits: no original Spring/MySQL deployment; daily retraining from scratch, no EWC; no original checkpoint reproduction. Model files are not stored; registry versions point to a model configuration plus the recorded data and code commits.
