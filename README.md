# Multi-Agent Requirement-Driven Test Generation

This project is a thesis prototype for generating automated tests from requirement documents:

1. RAG parses requirement Markdown into semantic chunks.
2. Creator/Auditor agents generate and review structured test cases.
3. Page/Test agents generate Playwright + Pytest code with Page Object Model.
4. The generated tests run against the local Flask ecommerce target app.
5. The self-healing module diagnoses execution failures and applies repair strategies.

## Quick Verification

```bash
python scripts/verify_project.py
```

Expected result:

```text
26 passed
[verify] OK: full generated suite passed
```

On Windows, Playwright may need permission to start browser subprocesses. If a
sandboxed run fails with `PermissionError: [WinError 5]`, rerun the verification
outside the restricted sandbox before treating it as a framework failure.

## Self-Healing Demo

```bash
python scripts/run_healing_demo.py
```

The demo injects an over-broad Playwright locator, verifies the failure,
classifies it as a locator issue, repairs it, and reruns the healed script.
The report is written to `experiments/results/healing_demo.json`.

The verification script compiles the framework, runs the full pipeline, starts the target Flask app, executes the generated Playwright tests, and stops the app.

## Common Commands

```bash
python main.py rag --query "登录失败"
python main.py generate --module login --no-rl
python main.py pipeline --module search
python main.py pipeline --profile legacy --no-rl
python main.py heal artifacts/generated/output/test_search.py --dir artifacts/generated/output --fix
python main.py experiment --type healing
python scripts/run_healing_demo.py
python experiments/tune_reward_weights.py --n-trials 40
python experiments/run_healing_scheduler_study.py simulate --seeds 200
```

## Configuration

The default `pipeline` target is the local Spree Commerce storefront at `http://127.0.0.1:3001/us/en`. It loads the revision PPO checkpoint, binds audited product, search, and cart requirements to supported Playwright workflows, and enables local LinUCB repair. Start the Spree backend and storefront before running it. Set `LLM_MOCK=1` for offline generation, add `--regression` to verify an independent pytest case after a fix, or use `--no-execute` for generation and script binding only.

Use `--target flask` with `target_app` for the Flask comparison or `--profile legacy` for the historical default behavior.

The default checkpoint is `artifacts/experiments/ppo_20261120/generation_ppo_seed_0.zip`. Use `--safe-ppo-model` to supply a checkpoint produced by `experiments/run_generation_policy_benchmark.py --save-models`, or `--audit-threshold` to run the shared-gate rule.

Use `.env.example` as the template. The default embedding backend is `tfidf` because it is deterministic and avoids HuggingFace cache/symlink issues on Windows.

To use sentence-transformers explicitly:

```bash
set EMBEDDING_BACKEND=sentence-transformers
```

## Current Demo Scope

The Spree implementation reports both matched reference requirements and mapped executable workflows. The local Flask demo in `target_app/` remains available for framework verification and historical comparisons.

## Repository Layout

- `framework/`: generation, audit, reinforcement-learning (`safe_generation_env.py`, `budgeted_healing.py`, `contextual_healing_bandit.py`), and self-healing (`repair_trust.py`, `healing_agent.py`) code.
- `experiments/`: reproducible benchmarks, Optuna reward tuning (`tune_reward_weights.py`), and healing scheduler studies (`run_healing_scheduler_study.py`, `run_budgeted_browser_healing.py`).
- `target_app/`: compact Flask application used by the verified test suite.
- `my-store/`: larger Spree/Next.js system used for realistic experiments.
- `tests/`: framework unit and integration tests.
- `scripts/`: verification, demos, and document-generation utilities.
- `docs/`: project notes, thesis material, proposals, and presentations.
- `artifacts/`: local generated tests, logs, renders, and build caches; heavy artifacts are ignored by Git.

## Thesis Evidence Artifacts

- `experiments/results/healing_demo.json`: strict-mode locator failure before/after self-healing.
- `experiments/results/agent_traces/*.jsonl`: prompt/response traces for Creator, Auditor, and Healing agents when tracing is enabled.
- `experiments/results/agent_pipeline_*.json`: generated cases, artifacts, and evaluation metrics for each pipeline run.
