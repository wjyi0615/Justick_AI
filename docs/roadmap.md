# Development roadmap

Goal: reconstruct the 2025 service and improve the ML development/operations workflow. Not a new generic MLOps platform.

| Phase | Scope | Status |
| --- | --- | --- |
| 1 | Verify standalone pipeline and integrated service | Done (#1, #4, #6) |
| 2 | Restore service/model capabilities | Live ingestion from the official API (#9, #11–#13); HGB/XGBoost compared on a shared holdout. LSTM/DLinear adapters and EWC not started |
| 3 | ML infrastructure | MLflow tracking with lineage tags (#18); registry with evaluation-based promotion (#19); daily deployment to Pages (#10, #15). Rollback is by alias only; no separate inference endpoint |
| 4 | Final verification and publication | README with architecture, numbers and operating fixes; status kept per merge |
| Future | AI agent / MCP / LLM analysis | Excluded from current scope |

Next candidates: a PyTorch sequence model as a third candidate through the same gate; alerts on failed runs and stale data; run and promotion history on the site.

Prefer bounded substeps. Do not install infrastructure components solely to match a job posting. No claim that model results improve until measured.
