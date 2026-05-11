# Multi-Agent Optimizer Discovery Workflow and DSL Design Space

This document summarizes the current `autoresearch` system in a form intended to be easy to hand to another LLM for paper drafting. It focuses on what the code actually does today, not an idealized future version.

## 1. Project Goal

The project is a program-synthesis system for discovering neural network optimizers. The discovered objects are not arbitrary Python optimizers; they are programs written in a constrained optimizer DSL. The system then:

1. compiles the DSL into executable PyTorch optimizer code,
2. evaluates the optimizer in a fixed multi-stage language-model training benchmark,
3. feeds back performance, compile failures, and search-history information into a search loop.

The current research target is not just "improve training loss on a small model." The active objective is specifically to find optimizer programs that survive a multiscale progression:

- `49.8M`
- `96.0M`
- `201.1M`
- `514.3M`

The current multi-agent configuration is explicitly biased toward passing the final `514.3M` stage, rather than maximizing lower-scale score only.

## 2. High-Level System Structure

The current system is composed of five layers:

1. **Multi-agent orchestration layer**
   - entrypoint: `multi_agent_search.py`
   - orchestrator: `openevolve_optimizer/multi_agent/orchestrator.py`
   - agent definitions: `openevolve_optimizer/multi_agent/agents.py`
   - shared memory / candidate records: `openevolve_optimizer/multi_agent/models.py`

2. **Optimizer DSL task wrapper**
   - initial program: `openevolve_optimizer/initial_program.py`
   - task evaluator: `openevolve_optimizer/evaluator.py`
   - DSL extensions: `openevolve_optimizer/dsl_extensions.py`

3. **DSL compiler**
   - compiler backend: `auto_design/DSL_compiler.py`
   - vendored equivalent also exists under `third_party/nanoGPT_visual/auto_design/DSL_compiler.py`

4. **Training / evaluation harness**
   - fast search-time trainer: `trainers/train_dsl.py`
   - model profiles: `runtime/model_profiles.py`
   - dataset/tokenizer utilities: `prepare.py`

5. **OpenEvolve infrastructure**
   - config dataclasses: `third_party/openevolve/openevolve/config.py`
   - program database / signature tracking / map-elites support: `third_party/openevolve/openevolve/database.py`

The multi-agent workflow is implemented as an **incremental layer on top of the existing evaluator/compiler pipeline**, not as a rewrite.

## 2.1 LLM Backend in the Current System

All LLM-using agent roles currently share the same backend model configuration:

- Theorist uses it for hypothesis generation.
- Designer uses it for DSL candidate generation.
- Engineer uses it only if repair is needed.
- Reviewer uses it for supplementary critique / DSL-evolution suggestions.

The model is configured in YAML under `llm.primary_model`, but the runtime entrypoint can override that from `.env`:

- `AUTORESEARCH_API_BASE`
- `AUTORESEARCH_API_KEY`
- `AUTORESEARCH_API_MODEL`

In the current local setup, the `.env` override mechanism is active, so the actual model used by the agent roles can differ from the literal model name written in the YAML file.

## 3. Current Multi-Agent Workflow

### 3.1 Agent Roles

There are currently **four cooperating agent roles**:

### Theorist

Purpose:
- proposes optimizer hypotheses,
- suggests search priors,
- reasons about failure modes,
- optionally suggests pressure toward DSL extension.

Inputs:
- best historical candidate,
- recent failures,
- recent target-stage failures,
- accepted DSL extensions,
- local paper briefs if provided,
- current objective and target stage.

Outputs:
- `hypothesis`
- `search_priors`
- `parent_strategy`
- `dsl_pressure`
- `extension_request`

The Theorist does not directly emit executable code.

### Designer

Purpose:
- translates the Theorist's hypothesis into concrete DSL optimizer candidates.

Behavior:
- emits DSL text, not raw Python,
- creates several candidates per round,
- applies deterministic parameter perturbations across candidates in the same round,
- falls back to deterministic DSL templates if the LLM output fails.

Outputs:
- `dsl_text`
- `design_notes`
- `used_extensions`
- Python wrapper containing `DSL = """..."""`.

### Engineer

Purpose:
- compiles, repairs, and evaluates candidates.

Behavior:
- sends wrapped DSL to the existing evaluator,
- captures metrics and artifacts,
- if there is a compile error, may do at most one repair step,
- otherwise returns the compiled/evaluated candidate unchanged.

The Engineer reuses the original compiler and evaluator. This is important: compile/eval semantics are not agent-invented; they are inherited from the existing pipeline.

### Reviewer

Purpose:
- scores novelty, validity, and performance,
- computes an objective-aware selection score,
- decides whether Stage 2 DSL evolution should trigger.

Behavior:
- checks signature novelty against previously seen DSL programs,
- scores target-stage progress,
- computes a scalability proxy,
- penalizes candidates that specifically fail at the target stage,
- triggers DSL evolution when repeated failures or plateau conditions appear.

Outputs include:
- `novelty_score`
- `validity_score`
- `performance_score`
- `overall_score`
- `target_stage_score`
- `scalability_score`
- `selection_score`
- `stage2_signal`
- `extension_proposal`

## 4. Shared Memory and Search State

The multi-agent loop maintains explicit shared memory:

- messages exchanged by agent roles,
- all candidate records,
- candidate ordering,
- accepted DSL extensions,
- stage-2 history,
- best candidate by `combined_score`,
- best candidate by `selection_score`,
- optional local paper briefs.

This memory is not just logging. It materially changes future search:

- Theorist conditions on recent failures and best candidates.
- Reviewer conditions on plateau and repeated target-stage failures.
- parent selection uses `selection_score`, not just `combined_score`.
- accepted DSL extensions alter what the Designer can legally express.

## 5. Two-Stage Evolution Workflow

### Stage 1: Optimizer Evolution

Stage 1 keeps the DSL fixed and searches over optimizer programs inside that DSL.

Each round does the following:

1. choose a base candidate from shared memory using objective-aware selection,
2. ask the Theorist for a hypothesis and priors,
3. ask the Designer to produce several DSL candidates,
4. ask the Engineer to compile/evaluate each candidate,
5. ask the Reviewer to score each candidate and decide whether DSL evolution is needed,
6. register all reviewed candidates into the database and shared memory.

The current configuration typically runs:

- `candidates_per_round = 4`
- parallel evaluator concurrency `= 4`

So the search behaves as "4 optimizer candidates per round, evaluated in parallel on up to 4 GPUs."

### Stage 2: DSL Evolution

Stage 2 is triggered when the Reviewer decides that the current search space is not expressive enough or has plateaued.

The current implementation is intentionally minimal:

- it does **not** rewrite the compiler,
- it does **not** change the full DSL grammar,
- it accepts only a narrow class of safe DSL extensions,
- then returns to Stage 1.

Today, Stage 2 works by accepting **macro-like DSL extensions** that are expanded before compilation.

This keeps the overall system runnable and conservative while still allowing the language to grow.

## 6. Bootstrap and Seed Initialization

Before active evolution, the workflow bootstraps a population from:

- the `initial_program.py`,
- configured seed programs,
- historical top programs,
- evaluator cache hits.

Important implementation detail:

- seed programs are checked against a persistent evaluator cache,
- cached seeds are loaded immediately without retraining,
- only uncached seeds require full evaluation.

This makes startup much faster and allows the multi-agent loop to begin with a rich historical prior.

## 7. Current Evaluation Protocol

The evaluator performs a deterministic, stage-based optimizer assessment.

### 7.1 DSL Evaluation Pipeline

For each candidate:

1. extract DSL text from Python wrapper,
2. apply accepted DSL macro extensions,
3. canonicalize DSL and check evaluator cache,
4. compile DSL to PyTorch optimizer code,
5. estimate optimizer state memory,
6. launch multiscale training stages,
7. aggregate results into `combined_score`, `val_bpb`, and other metrics.

### 7.2 Multiscale Stages

Current search-time stages are:

- `stage_49p8m`
- `stage_96p0m`
- `stage_201p1m`
- `stage_514p3m`

Each stage uses a fixed number of optimization steps, not fixed wall-clock time.

Promotion to the next stage is controlled by thresholds for early stages. The last stage currently has no promotion threshold because it is the terminal objective.

### 7.3 Hybrid Training Setup

The search-time trainer does not hand the entire model to the discovered optimizer.

Instead, it uses a **hybrid optimizer split**:

- transformer matrix parameters are optimized by the compiled DSL optimizer,
- embeddings, output head, value embeddings, and scalar parameters are still trained with AdamW.

This is important for paper writing because the discovered object is best described as:

"a learned/update-programmed optimizer for the matrix-parameter subset of the model, embedded inside a hybrid training stack,"

rather than as a full end-to-end replacement for every parameter class.

### 7.3 Metrics

Important returned metrics include:

- `combined_score`
- `cross_scale_score`
- `val_bpb`
- `last_completed_val_bpb`
- `completed_stages`
- `target_stages`
- `failed_stage`
- `opt_state_mem_mb`
- `n_states`
- per-stage completion flags such as `stage_49p8m_completed`

The multi-agent Reviewer then transforms these raw evaluator outputs into objective-aware scores.

## 8. How the Current Objective is Defined

The current objective is configured as:

- `objective_name: pass_stage_514p3m`
- `target_stage_name: stage_514p3m`

This means:

- lower-scale combined score still matters,
- but only as a secondary signal,
- actual reachability of the target stage is explicitly rewarded,
- repeated failure at the target stage is explicitly penalized,
- low-memory / lower-state / smoother-scaling candidates receive additional credit.

This objective shaping is a major difference between the current system and a naive "maximize combined_score" search.

## 9. Local Paper-Summary Input for the Theorist

The current Theorist now supports **local paper-summary input**.

This feature is intentionally lightweight:

- the system does not scrape papers automatically,
- it does not parse PDFs directly,
- instead, it reads local human-curated paper summary files from a directory.

Supported formats:

- `.md`
- `.txt`
- `.json`

For each file, the system extracts:

- title,
- summary,
- optional keywords.

These are injected into the Theorist prompt as additional context. This gives the search loop a way to incorporate literature priors while staying deterministic and auditable.

Recommended use:

- write short summaries of optimizer papers,
- emphasize transferable mechanisms rather than prose,
- include risks, not only claimed advantages.

The active config points this to:

- `openevolve_optimizer/paper_briefs/`

## 10. Optimizer DSL: What the Search Space Actually Looks Like

The discovered optimizer is written in a compact DSL with a Python wrapper.

Typical wrapper:

```python
DSL = """
meta kind = Mat2D
hparam lr = 0.02
state m = momentum * m + (1 - momentum) * grad
update = polar(m)
"""
```

The system mutates the contents of the `DSL = """..."""` string, not arbitrary Python code.

### 10.1 Core Program Structure

A DSL optimizer program usually contains:

1. `meta` declarations
2. `hparam` declarations
3. state declarations and intermediate computations
4. final `update = ...` expression

The last line must define the optimizer update.

### 10.2 Meta Controls

The DSL supports metadata that shapes backend semantics and admissible state structure.

Representative examples include:

- `meta kind = Mat2D`
- `meta mask_seed = 123`
- `meta block_mask_granularity = module`

The broader DSL roadmap also documents support for backend-semantic controls such as:

- bias correction control,
- decoupled weight decay control,
- update sanitization,
- update RMS clipping,
- state dtype / init control.

These meta controls matter because they move the language from "optimizer formula only" toward "formula + execution semantics."

### 10.3 Hyperparameters

Hyperparameters are declared explicitly:

- `hparam lr`
- `hparam beta1`
- `hparam beta2`
- `hparam tau`
- `hparam gamma`
- `hparam warmup`
- `hparam wd`

The search often edits both structure and these parameters, but the system is explicitly biased against pure hyperparameter-only mutation.

### 10.4 State Declarations

The DSL supports multiple kinds of persistent optimizer state.

Common state forms:

- `state` for dense tensor-like parameter state
- `state_mat` for matrix-shaped state
- `state_row` for row-reduced state
- `state_col` for column-reduced state
- `state_block[br, bc]` for compressed block-grid state
- `state_scalar` for per-parameter scalar state
- `global_state_scalar` for optimizer-wide scalar state

These state forms are central to the search space because they control the tradeoff between:

- optimizer memory,
- inductive bias,
- cross-scale robustness,
- and structured preconditioning.

### 10.5 Operator Families in the DSL

The current DSL backend supports a fairly rich operator space.

#### Momentum / optimizer primitives

- `nesterov(...)`
- `polar(...)`
- `sign(...)`
- `sign_agree(...)`

#### Row/column normalization and reductions

- `row_norm(...)`
- `col_norm(...)`
- `row_mean(...)`
- `col_mean(...)`
- `row_var(...)`
- `col_var(...)`
- `row_rms(...)`
- `col_rms(...)`

#### Block / tiled operators

- `block_mean(...)`
- `block_rms(...)`
- `block_max(...)`
- `block_min(...)`
- `block_cossim(...)`
- `block_mask(...)`

#### Linear algebra / structured preconditioning

- `block_inv_sqrt(...)`
- `project_psd(...)`
- `low_rank(...)`
- `sketch(...)`
- `project_rank(...)`
- `project_fro(...)`

#### Scalar / control / logic

- `where(...)`
- `%`
- `//`
- `and`
- `or`
- `not`

This means the actual design space already spans:

- first-order momentum families,
- Adam/RMS-style adaptive methods,
- Muon-like polar optimizers,
- Shampoo-like second-order preconditioners,
- MAGMA-style block masking,
- low-rank/sketched preconditioners,
- schedule-like or branch-like logic.

### 10.6 What the Search is Actually Biased Toward

Although the language is broad, the current search is especially biased toward the following regions:

- Muon / polar-based updates,
- Nesterov + polar lookahead,
- reduced row/column statistics,
- block masking / MAGMA-like designs,
- module-granularity masked updates,
- block/tiled preconditioners,
- low-rank and sketched second-order variants,
- lower-state, lower-memory structured optimizers.

This bias comes from:

- the initial program comments,
- seed population design,
- prompt priors,
- current target objective,
- and accepted Stage 2 extensions.

## 11. Current Stage-2 DSL Extension Mechanism

Today, the system supports exactly one officially accepted extension class:

- `primitive_macro`

These are registered in a local extension registry and expanded before compilation.

Current built-in examples:

- `mix(a, b, alpha)`
- `gated(value, gate)`
- `stable_mix(a, b, gate)`

These are intentionally small but useful. They let the system add new composition operators without rewriting the full compiler.

In practice, Stage 2 currently explores:

- branch mixing,
- learned gating,
- smoother interpolation between update branches,
- replacing hard switches with soft switches.

## 12. What the Current DSL Does *Not* Yet Fully Do

Even though the DSL is already fairly rich, some opportunities remain either incomplete or only lightly supported:

- richer DSL evolution beyond macros,
- new state-shape classes introduced dynamically during search,
- more expressive type rules during runtime language growth,
- more explicit trust-ratio or norm-capping primitives,
- stronger branch routing operators,
- truly paper-faithful auto-import of literature mechanisms.

So the current system should be described as:

"a multi-agent optimizer discovery system with a rich fixed DSL and a minimal but runnable Stage-2 DSL evolution mechanism."

That wording is more accurate than claiming full open-ended language invention.

## 13. Determinism and Reproducibility

The current workflow is designed to be reasonably reproducible:

- explicit random seed in config,
- deterministic shared-memory bookkeeping,
- deterministic candidate naming,
- persistent evaluator cache,
- cached seed bootstrapping,
- logged events and candidate artifacts,
- logged DSL extensions and extension history.

When a seed is fixed, the system is much more reproducible than a free-form agent loop, though exact reproducibility still depends on external API behavior, hardware, and training nondeterminism.

## 14. Logging and Artifacts

The system writes extensive structured logs, including:

- `events.jsonl`
- per-round `theorist.json`
- per-candidate designer outputs
- compiled candidate programs
- reviewer outputs
- stage-2 decisions
- accepted DSL extensions
- final best program
- objective-best program
- paper-summary load manifest

This makes it possible to reconstruct:

- why a candidate was proposed,
- what failed during compile/eval,
- why the Reviewer triggered DSL evolution,
- and which DSL mutations were accepted.

## 15. A Clean Paper-Framing of the System

If this system is described in a paper, a faithful framing would be:

### Problem

Discover optimizer programs that scale beyond small-model wins and remain viable at larger model sizes.

### Method

Use a constrained optimizer DSL plus a multi-agent collaborative search loop:

- Theorist proposes hypotheses,
- Designer instantiates optimizer programs,
- Engineer compiles and evaluates them in a fixed multiscale benchmark,
- Reviewer scores them and decides when the language itself should grow.

### Key technical choices

- optimizer search happens inside a structured DSL, not raw code,
- evaluator is a real training loop rather than static proxy scoring,
- objective is explicitly multiscale,
- Stage 2 allows minimal language growth without rebuilding the compiler,
- local paper summaries can inject literature priors into the Theorist.

### Main practical contribution

The system combines:

- program synthesis,
- structured optimizer language design,
- multiscale training-based evaluation,
- and multi-agent search with explicit division of labor.

## 16. Current Limitations That Should Be Acknowledged Honestly

For a draft paper, the following caveats should be stated clearly:

1. The "multi-agent" system is role-structured but implemented inside one orchestrated process, not fully independent distributed agents.
2. Stage 2 DSL evolution is currently minimal and macro-based.
3. Theorist's paper-reading ability is currently based on local curated summaries, not full autonomous literature retrieval.
4. Search quality still depends strongly on seed population and evaluator cache.
5. The main unresolved empirical bottleneck is robust transition into the `514.3M` stage.

These limitations do not weaken the work; they simply define the current boundary of the implemented system.

## 17. One-Sentence Summary

The current `autoresearch` system is a multi-agent, multiscale optimizer-discovery framework in which a constrained optimizer DSL, a real training-based evaluator, and a minimal DSL-evolution mechanism are combined to search for optimizer programs that remain stable as model scale increases.
