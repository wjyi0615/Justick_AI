# Development roadmap

Goal: reconstruct the 2025 service and improve the ML development/operations workflow. Not a new generic MLOps platform.

| Phase | Scope | Status |
| --- | --- | --- |
| 1 | Verify standalone pipeline and integrated service | Done (#1, #4, #6) |
| 2 | Restore service/model capabilities | Live ingestion from the official API (#9, #11–#13); selection per horizon block (1–7, 14, 28 days) among HGB, XGBoost and DLinear on a shared holdout (#32, #33, #36); forecast explanations (#37); LSTM measured and kept out of the daily run for cost (#35). EWC and the April–June training window deliberately not reproduced ([decision 0001](decisions/0001-model-candidates.md)) |
| 3 | ML infrastructure | MLflow tracking with lineage tags (#18); registry with evaluation-based promotion (#19); daily deployment to Pages (#10, #15); performance monitoring with backtest and live records kept apart. Rollback is by alias only; no separate inference endpoint |
| 4 | Final verification and publication | README with architecture, numbers and operating fixes; status kept per merge |
| Future | AI agent / MCP / LLM analysis | Excluded from current scope |

Next candidates: walk-forward backtests; alerts on failed runs and stale data; alerts when live error stays above persistence.

Prefer bounded substeps. Do not install infrastructure components solely to match a job posting. No claim that model results improve until measured.
