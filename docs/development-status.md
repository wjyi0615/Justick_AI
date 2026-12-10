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
