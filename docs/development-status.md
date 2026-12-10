# Development status — 2026-12-10

Branch: `feat/reproducible-ml-pipeline` · [Draft PR #1](https://github.com/wjyi0615/Justick_AI/pull/1). Main is unchanged.

## Verified baseline

Commit `a8694d6`: [pipeline CI](https://github.com/wjyi0615/Justick_AI/actions/runs/48497465576) and [integrated CI](https://github.com/wjyi0615/Justick_AI/actions/runs/48497465795) passed, including all 12 series and Compose HTTP checks.

Commit `31f9ad5`: [pipeline CI](https://github.com/wjyi0615/Justick_AI/actions/runs/48499357649) passed; [integrated CI](https://github.com/wjyi0615/Justick_AI/actions/runs/48499357800) backend/frontend passed, but Compose HTTP check failed with curl exit 56 (connection reset immediately after starting Nginx). Logs show batch published 12 series and API healthy. Browser check and evidence upload were not reached.

## Current change — Phase 1 fix / Phase 2.1

- Bounded HTTP retries cover transient connection resets for all Compose smoke endpoints.
- Shared tabular forecasting contract with unchanged default HistGradientBoostingRegressor and optional XGBoost adapter.
- Trusted local artifact save/load, strict JSON metadata, model identity, runtime versions.
- Comparison command verifies identical evaluation examples, dataset hashes and baseline predictions; reports separate metrics with no automatic winner/promotion.
- Dedicated CI for XGBoost dependency, serialization and historical comparison. Existing web service remains on the default estimator.
- Latest CI results must be verified for this revision. Do not claim actual screenshots or model superiority before evidence is available.

## Next steps

1. Check current integrated CI and model comparison CI. Inspect browser evidence and numerical results; fix any failure.
2. Add sequence feature construction and LSTM/DLinear adapters with the same leakage-aware protocol; evaluate EWC separately.
3. Add verified MLflow tracking and model lineage, registration, explicit promotion/rollback, and inference service.
4. Finalize verified documentation and screenshots. No AI Agent or MCP in current scope. Do not merge without approval.

Known limits: no live crawler, retail/weather, original Spring/MySQL deployment, original online EWC checkpoints or current-price forecasts. No authenticated public deployment. MLflow integration not execution-verified yet.

## Repository workflow and CI repair

- Commit `77ce0cb`: [pipeline CI](https://github.com/wjyi0615/Justick_AI/actions/runs/48499867173) and [model comparison CI](https://github.com/wjyi0615/Justick_AI/actions/runs/48499867251) passed; comparison tests: 4 passed. [Integrated CI](https://github.com/wjyi0615/Justick_AI/actions/runs/48499867175) passed backend, frontend and Compose HTTP checks, but failed installing Playwright 1.51 on Ubuntu 26.04. No browser screenshots were generated.
- Pin CI runner to Ubuntu 24.04, supported by the existing Playwright release. Keep all three workflows running for every PR targeting main (remove path filters); add stable Integration gate requiring all integration jobs to succeed.
- Owner requested branch-per-task development with verified PR merges. Finish this bootstrap PR, then branch from updated main for each new task. Main must not be directly written to or force-pushed.
- Branch protection read shows main unprotected; administration endpoint returns 403. Repository ruleset/branch-protection settings require owner action through GitHub settings. No protection change has been made by the connector.
- New CI must pass before PR #1 is merged. Earlier results do not verify the new revision.
