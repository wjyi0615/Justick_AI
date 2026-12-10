# Justick contributor guide

- Read `docs/development-status.md` and `docs/roadmap.md` first. Verify the actual branch and CI rather than assuming the document is current.
- Preserve 2025 research notebooks, datasets and original team credits. The independent 2026 reconstruction is in `app/` and `rebuild/`.
- Only read relevant historical files; never load untrusted serialized model files. No credentials or production data in Git.
- Keep calendar-horizon labels and feature availability explicit; evaluate on time-separated holdout data against persistence.
- Never claim a historical replay is a live forecast. Separate verified features, unverified code and future plans.
- Prefer small reviewable commits; run appropriate tests and update status with exact commit/run links. Do not merge or publish a deployment without user authorization.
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
