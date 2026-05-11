# Source Inventory And GitHub Release Policy

This note records the local project investigation used to build the `optscienist` release directory.

## Investigated Local Sources

- Sibling `autoresearch`: main integration workspace; already contained the OpenEvolve optimizer task, evaluator, multi-agent workflow, trainers, watchdogs, analysis helpers, and initial vendored third-party code.
- Sibling `nanoGPT_visual`: optimizer-focused nanoGPT fork; provided the DSL compiler, optimizer implementations, benchmark configs, plotting scripts, and older optimizer-agent utilities.
- Sibling `nanochat_vanilla`: clean nanochat training/evaluation base; provided the validation package, scripts, tasks, and tests used for long-run optimizer checks.
- Sibling `openevolve`: upstream-style OpenEvolve source tree; provided a clean source-only copy of the evolution engine.
- Sibling `nanochat`: inspected as a related local training workspace, but the active optimizer-validation path in this project uses `nanochat_vanilla`, so local outputs and dataset helpers from `nanochat` were not copied.

## Included In `optscienist`

- Main project code copied from `autoresearch`: `runtime/`, `trainers/`, `watchdogs/`, `runners/`, `analysis/`, `agent/`, top-level compatibility wrappers, and `openevolve_optimizer/`.
- OpenEvolve multi-stage search assets: `openevolve_optimizer/config*.yaml`, `evaluator.py`, `initial_program.py`, `system_prompt.txt`, `sync_top_seed_programs.py`, and the `multi_agent/` package.
- Multi-agent design optimizer: `multi_agent_search.py` plus `openevolve_optimizer/multi_agent/{models.py,agents.py,orchestrator.py,paper_inputs.py}`.
- nanoGPT optimizer/DSL assets: `third_party/nanoGPT_visual/auto_design/`, `optimizers/`, `config/`, benchmark runners, plotting helpers, and docs copied from `nanoGPT_visual`.
- nanochat evaluation environment: `third_party/nanochat_vanilla/nanochat/`, `scripts/`, `tasks/`, `tests/`, lockfile, and metadata copied from `nanochat_vanilla`.
- Evolution engine: `third_party/openevolve/` copied from the sibling `openevolve` tree, excluding VCS/cache artifacts.

## Excluded From GitHub Snapshot

- VCS and environments: `.git/`, `.venv/`, `__pycache__/`, `*.pyc`, `.pytest_cache/`, local worktrees, and cache directories.
- Secrets: `.env` was excluded; only `.env.example` is kept.
- Training and search outputs: `experiments/`, `nanochat_*_runs/`, `pareto_opt/`, `openevolve_optimizer/eval_cache/`, `openevolve_optimizer/openevolve_results*/`, and `openevolve_optimizer/multi_agent_runs/`.
- Generated current-candidate state: root `current_dsl_opt.py`, root `current_dsl_config.py`, and live `openevolve_optimizer/dsl_extensions_registry.json` were removed. The template is `openevolve_optimizer/dsl_extensions_registry.example.json`.
- Large/local artifacts: model/data caches, nanoGPT `out-*` runs, logs, `results.tsv`, root-level generated Pareto images, and the local paper PDF under `paper/`.

## Upload Checklist

Run these from the parent directory before publishing:

```bash
cd optscienist
git init
git status --ignored
git add .
git status --short
```

Before the first push, confirm that `git status --short` does not include `.env`, `.venv`, cache directories, `nanochat_*_runs`, `openevolve_results*`, model checkpoints, or local datasets.
