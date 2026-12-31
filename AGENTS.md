# Justick contributor guide

- Read `docs/development-status.md` and `docs/roadmap.md` first. Verify the actual branch and CI rather than assuming the document is current.
- Preserve 2025 research notebooks, datasets and original team credits. The independent 2026 reconstruction is in `app/` and `rebuild/`.
- Only read relevant historical files; never load untrusted serialized model files. No credentials or production data in Git.
- Keep calendar-horizon labels and feature availability explicit; evaluate on time-separated holdout data against persistence.
- Never claim a historical replay is a live forecast. Separate verified features, unverified code and future plans.
- Never commit or push directly to main, force-push, or delete main.
- For each new task, start a fresh feature/fix branch from the latest main; one focused PR per task. Fix failures on that PR's branch, rather than opening unrelated work on it.
- Before merging, verify the exact PR head, base freshness, mergeability, and successful results of Rebuild ML pipeline (test), Model comparison (compare), and Integrated Justick (including Integration gate). Do not treat missing, skipped, cancelled or failed checks as success. Inside `compare`, the historical comparison step runs only when `rebuild/`, `data/` or its workflow changed; its skip on other PRs is expected.
- The owner authorizes merging verified PRs as the normal workflow; use the GitHub PR merge endpoint with expected head SHA, not a direct update of main. Do not bypass protection or publish a deployment without separate authorization.
- After merge, verify main and start the next task from the updated main. Update status with exact commit/run links. The current bootstrap PR #1 is the exception to the one-task scope because it contains prior work.
- Current scope excludes AI agents, MCP and LLM report generation.

## Working style (pstack)

Adapted from Lauren Tan's [pstack](https://github.com/cursor/plugins/tree/main/pstack) (MIT). These rules apply to every agent, including Claude and Codex. Install pstack itself if your tool supports it; this section still wins on repo-specific points.

- Start by stating the goal and the smallest change that meets it. Open the PR's `## Why` with the same goal.
- Pick one playbook per task:
  - Refactoring: behavior does not change. Pin it first with a characterization test or an equivalence script on real outputs; type checks do not count. For `rebuild/`, compare normalized outputs of all 12 crop/grade series against main. Subtract before adding, move in small steps that keep the pin green, and revert any change that does not reduce reader load.
  - Feature: name the data shape first. When a change crosses a function boundary, sketch two shapes and pick the one where each piece of state has one owner and callers know least.
  - Bug fix: reproduce with a failing test, fix the root cause, and add no symptom guards.
- Make the smallest diff. Keep each decision in one place. Prefer a table or typed model over repeated branches, but keep boring code when the shape is clear.
- When replacing an internal API, migrate every caller and delete the old one in the same PR. No compatibility shims.
- Test behavior that callers can observe, not internals.
- Verify against the real artifact and script the check. Label claims as measured, inferred or guess.
- Order commits as subtraction, then reshape, then cleanup, each passing on its own.
- PR title: `type(scope): subject`. Body under 40 lines with `## Why`, `## What changed`, `## Scope`, `## Tradeoffs`, `## Blast Radius`, `## Verification`, dropping empty ones. Open PRs ready, not draft.
- No comments that restate code. Delete dead code instead of commenting it out.
- Proceed on reversible work without asking. Pause for irreversible actions such as force-push, deployment or data deletion.

## Multiple agents

- One agent per branch. Before starting, check open PRs and remote branches, and never commit to another agent's branch.
- Codex branches use the `codex/` prefix. Other agents use `feat/`, `fix/`, `refactor/` or `docs/`.
- Hand off through `docs/development-status.md`: update it after each merge with the commit and CI links.

## Commands

```sh
pip install -r app/requirements.txt
OMP_NUM_THREADS=2 python -m pytest rebuild/tests app/tests -q
docker compose up --build -d
# Optional browser evidence: pip install playwright==1.51.0; python -m playwright install chromium
python app/tests/browser_smoke.py
docker compose down
```
