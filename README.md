# OptScienist

**[OPTScientist project homepage](https://lzz-z.github.io/Optscientist/)** — method overview, selected research results, optimizer programs, and experimental protocol notes.

`optscienist` is a cleaned, GitHub-ready snapshot of the automatic optimizer-discovery workbench that was assembled from the local `autoresearch`, `nanoGPT_visual`, `nanochat_vanilla`, and `openevolve` projects.

The directory name intentionally follows the requested spelling: `optscienist`.

## What Is Included

- `OpenEvolve` multi-stage search: prompt, seeds, evaluator, configs, result synchronizer, and watchdog launchers live under `openevolve_optimizer/` and `watchdogs/`.
- Multi-agent optimizer design: `multi_agent_search.py` runs the Theorist / Designer / Engineer / Reviewer loop in `openevolve_optimizer/multi_agent/`.
- DSL compiler and optimizer design space: `third_party/nanoGPT_visual/auto_design/` plus the nanoGPT optimizer benchmark files under `third_party/nanoGPT_visual/`.
- nanochat evaluation environment: `third_party/nanochat_vanilla/` contains the source-only nanochat training/evaluation stack used by long-run checks.
- Release notes and investigation record: `docs/SOURCE_INVENTORY.md` documents what was copied, excluded, and why.

## Repository Layout

```text
optscienist/
├── analysis/             # Pareto/result plotting helpers
├── runtime/              # Shared path/env resolution
├── trainers/             # Fast eval, baseline, and nanochat validation trainers
├── watchdogs/            # OpenEvolve and nanochat long-task supervisors
├── runners/              # Batch experiment and comparison wrappers
├── openevolve_optimizer/ # Search task definition, evaluator, seeds, configs
├── agent/                # Legacy DSL-agent and vLLM-oriented scripts
├── third_party/          # Source-only vendored dependencies
│   ├── nanoGPT_visual/   # DSL compiler, optimizer implementations, nanoGPT eval code
│   ├── nanochat_vanilla/ # nanochat package/scripts/tasks/tests used for validation
│   └── openevolve/       # Evolution engine source
├── docs/                 # Workflow notes, source inventory, selected figures
├── gpu_run.py            # Optional GPU keepalive helper
├── multi_agent_search.py # Direct multi-agent search entrypoint
└── train_dsl.py          # Compatibility wrapper for trainers/train_dsl.py
```

## Main Workflows

### 1. OpenEvolve Optimizer Search

- `watchdogs/watchdog_openevolve.py` launches local vLLM plus OpenEvolve.
- `watchdogs/watchdog_openevolve_api.py` uses an OpenAI-compatible remote API and reloads `.env` at each child restart.
- `openevolve_optimizer/config.yaml` defines the main search loop.
- `openevolve_optimizer/evaluator.py` extracts DSL, applies registered macro extensions, compiles optimizer code, and calls `trainers/train_dsl.py` for multiscale quick evaluation.
- `third_party/openevolve/` is a vendored source snapshot of the evolution engine.

### 2. Multi-Agent Two-Stage Search

`multi_agent_search.py` runs a minimal collaborative optimizer-design layer without replacing the OpenEvolve evaluator.

- `Theorist` proposes optimizer hypotheses, search priors, and Stage 2 DSL needs.
- `Designer` turns hypotheses into DSL candidates.
- `Engineer` compiles, repairs, and evaluates candidates through the existing evaluator.
- `Reviewer` scores novelty / validity / performance and decides when to trigger DSL evolution.

The two stages are:

- `Stage 1`: evolve optimizer programs inside the current DSL.
- `Stage 2`: accept narrow DSL macro extensions when repeated failures or plateaus suggest the DSL is too limited, then return to Stage 1.

Accepted runtime extensions are written to `openevolve_optimizer/dsl_extensions_registry.json`, which is intentionally ignored by Git. Use `openevolve_optimizer/dsl_extensions_registry.example.json` as the empty template.

### 3. Evaluation Environments

- Fast search evaluation uses `trainers/train_dsl.py` and the nanoGPT-style DSL compiler.
- Long-run validation uses `trainers/train_nanochat_d21_dsl.py`, `trainers/train_nanochat_d21_dsl_native.py`, and `third_party/nanochat_vanilla/`.
- Additional nanoGPT optimizer comparison code from `nanoGPT_visual` is available under `third_party/nanoGPT_visual/` for baseline optimizer experiments.

## Setup

```bash
cd optscienist
uv sync
```

If `uv` is not available, create a Python 3.10+ environment and install the dependencies from `pyproject.toml` manually. The pinned PyTorch wheel index is CUDA 12.8 in this snapshot.

For remote LLM calls, copy `.env.example` to `.env` and fill in your API settings:

```bash
cp .env.example .env
```

The environment variable prefix is still `AUTORESEARCH_*` for compatibility with the copied code.

## Example Runs

Run the multi-agent demo configuration:

```bash
python multi_agent_search.py \
  --config openevolve_optimizer/config_multi_agent_demo.yaml \
  --output-dir openevolve_optimizer/multi_agent_runs/demo \
  --train-gpu 0
```

Run the 514.3M-targeted configuration:

```bash
python multi_agent_search.py \
  --config openevolve_optimizer/config_multi_agent_514p3m.yaml \
  --output-dir openevolve_optimizer/multi_agent_runs/target_514p3m \
  --train-gpu 0,1,2,3
```

Run the API watchdog path:

```bash
python watchdog_openevolve_api.py
```

Optional GPU keepalive after long watchdog runs:

```bash
python gpu_run.py 0,1,2,3
```

## Key Files To Read First

1. `docs/SOURCE_INVENTORY.md`
2. `docs/multi_agent_workflow_and_dsl_space.md`
3. `openevolve_optimizer/config.yaml`
4. `openevolve_optimizer/evaluator.py`
5. `openevolve_optimizer/multi_agent/orchestrator.py`
6. `trainers/train_dsl.py`
7. `trainers/train_nanochat_d21_dsl_native.py`
8. `third_party/nanochat_vanilla/nanochat/optim.py`

## GitHub Release Notes

- This snapshot excludes `.git/`, `.venv/`, `.env`, caches, checkpoints, large training outputs, run logs, local result directories, and the local paper PDF.
- Source copies in `third_party/` are included directly so the repository is not dependent on sibling directories or symlinks.
- Runtime artifacts are ignored by `.gitignore`: `experiments/`, `nanochat_*_runs/`, `pareto_opt/`, `openevolve_optimizer/eval_cache/`, `openevolve_optimizer/openevolve_results*/`, and `openevolve_optimizer/multi_agent_runs/`.
- Historical env names and some internal identifiers still say `AUTORESEARCH` to avoid breaking launcher compatibility.
