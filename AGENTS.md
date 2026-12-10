# Justick contributor guide

- Read `docs/development-status.md` and `docs/roadmap.md` first. Verify the actual branch and CI rather than assuming the document is current.
- Preserve 2025 research notebooks, datasets and original team credits. The independent 2026 reconstruction is in `app/` and `rebuild/`.
- Only read relevant historical files; never load untrusted serialized model files. No credentials or production data in Git.
- Keep calendar-horizon labels and feature availability explicit; evaluate on time-separated holdout data against persistence.
- Never claim a historical replay is a live forecast. Separate verified features, unverified code and future plans.
- Never commit or push directly to main, force-push, or delete main.
- For each new task, start a fresh feature/fix branch from the latest main; one focused PR per task. Fix failures on that PR's branch, rather than opening unrelated work on it.
- Before merging, verify the exact PR head, base freshness, mergeability, and successful results of Rebuild ML pipeline (test), Model comparison (compare), and Integrated Justick (including Integration gate). Do not treat missing, skipped, cancelled or failed checks as success.
- The owner authorizes merging verified PRs as the normal workflow; use the GitHub PR merge endpoint with expected head SHA, not a direct update of main. Do not bypass protection or publish a deployment without separate authorization.
- After merge, verify main and start the next task from the updated main. Update status with exact commit/run links. The current bootstrap PR #1 is the exception to the one-task scope because it contains prior work.
- Current scope excludes AI agents, MCP and LLM report generation.

## Commands

```sh
pip install -r app/requirements.txt
OMP_NUM_THREADS=2 python -m pytest rebuild/tests app/tests -q
docker compose up --build -d
# Optional browser evidence: pip install playwright==1.51.0; python -m playwright install chromium
python app/tests/browser_smoke.py
docker compose down
```
