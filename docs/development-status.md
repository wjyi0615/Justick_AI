# Development status — 2026-12-10

Branch: `feat/reproducible-ml-pipeline` · [Draft PR #1](https://github.com/wjyi0615/Justick_AI/pull/1). Main remains unchanged by the reconstruction.

## Confirmed baseline

Commit `a8694d6a1d093e4e8bb19027cefa8f95c25edf50`:
- [Rebuild ML pipeline CI](https://github.com/wjyi0615/Justick_AI/actions/runs/48497465576): success.
- [Integrated Justick CI](https://github.com/wjyi0615/Justick_AI/actions/runs/48497465795): backend tests, all 12 crop/grade historical runs, React build, Compose startup and HTTP smoke check passed.

## Current changes (Phase 1 evidence)

- Browser test verifies crop/grade/period selectors, graph, experiment metadata and mobile layout.
- Collects actual API evaluation metrics for 36 crop/grade/horizon combinations, forecast evidence JSON and desktop/mobile screenshots as CI artifacts.
- Adds training module hash and Python version to run metadata; exposes provenance through the API.
- Adds this handoff and architecture/roadmap documentation.

**Latest commit verification is pending until its own CI completes.** Prior CI success is not evidence for the new browser checks. Numeric metrics and screenshots are not asserted in this document until generated.

## Next steps

1. Verify current-head CI; fix only observed issues. Inspect generated evidence.
2. Begin Phase 2 with common model interface and XGBoost comparison, preserving existing gradient boosting baseline.
3. Revisit original LSTM/EWC, DLinear and input/scheduling workflows, then Phase 3 tracking and model lifecycle.
4. Keep AI Agent out of scope. Do not merge without explicit approval.

Known limits: no live crawler, retail/weather, original Spring/MySQL deployment, original online EWC checkpoints, or current-price forecasts. No authenticated public service. Optional MLflow is implemented but not yet execution-verified.
