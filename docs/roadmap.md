# Development roadmap

Goal: reconstruct the 2025 service and improve the ML development/operations workflow. Not a new generic MLOps platform.

| Phase | Scope | Completion evidence |
| --- | --- | --- |
| 1 | Verify standalone pipeline and integrated service | Tests, all 12 series, browser selectors, screenshots and actual metrics; CI links |
| 2 | Restore service/model capabilities | Reproducible historical ingestion, XGBoost/LSTM/DLinear model comparison using common evaluation; EWC/DoubleAdapt reviewed separately; original team workflow and limitations documented |
| 3 | ML infrastructure | Real MLflow tracking verified; dataset/run/model lineage; common fit/predict/save/load contract; model registration and explicit evaluation-based promotion/rollback; separate inference endpoint and failure handling |
| 4 | Final verification and publication | Full integration tests, results and screenshots in README, reproducible instructions; user-reviewed PR |
| Future | AI agent / MCP / LLM analysis | Excluded from current scope |

Prefer bounded substeps. Do not install infrastructure components solely to match a job posting. Start Phase 2 with a common model contract and XGBoost baseline comparison; only add complex neural models once the evaluation protocol is stable. No claim that model results improve until measured. Do not claim original service parity before verifying missing features.
