# DSL Optimizer Design Space Roadmap

This roadmap orders the remaining DSL design-space gaps by **low cost / high reward first**.

## Priority Order

1. Phase 1: Make backend semantics explicit and configurable
   Why first: cheapest change with the biggest effect on search-space fidelity.
2. Phase 2: Upgrade the type system from coarse kind checks to shape-aware checks
   Why second: prevents silent shape mistakes once the search space gets richer.
3. Phase 3: Add scalar and cross-parameter persistent state
   Why third: unlocks trust-ratio, global EMA, and scheduler-like optimizers.
4. Phase 4: Add richer control-flow and scheduling primitives
   Why fourth: enables periodic or phased optimizer behavior.
5. Phase 5: Make state initialization and storage precision explicit
   Why fifth: improves memory-quality co-design and reproducibility.
6. Phase 6: Expand linear algebra / reduction primitives
   Why sixth: broadens second-order and structured-preconditioner exploration.

## Phase 1: Backend Semantics Control

Problem:
- The backend currently injects EMA bias correction, decoupled weight decay, non-finite sanitization, and update RMS clipping even when the DSL did not ask for them.

Deliverables:
- Support `meta bias_correction = true|false`
- Support `meta decoupled_wd = true|false`
- Support `meta sanitize_update = true|false`
- Support `meta clip_update_rms = true|false`
- Support `meta max_update_rms = <float>`

Success criteria:
- Legacy DSL programs behave exactly as before when no new meta flags are present.
- New programs can disable these backend behaviors and recover closer-to-paper optimizer semantics.

## Phase 2: Shape-Aware Type System

Problem:
- The current type system still collapses `(m,n)`, `(m,1)`, `(1,n)`, `(m,m)`, and `(n,n)` into coarse buckets.

Deliverables:
- Introduce distinct internal tensor shapes for full, row, col, left-square, right-square.
- Enforce legal broadcast/matmul/reduction rules statically.
- Improve compile-time diagnostics for row/col design mistakes.

## Phase 3: Scalar and Cross-Parameter State

Problem:
- There is no `state_scalar`, and no persistent optimizer state shared across parameters.

Deliverables:
- Add `state_scalar`
- Add global persistent state declarations for optimizer-wide statistics
- Add matching evaluator memory accounting

## Phase 4: Scheduling and Logic

Problem:
- The DSL cannot express periodic updates or richer stateful branching.

Deliverables:
- Add `%`, `//`, logical ops, and maybe `select`/`case` style branching
- Enable updates like “refresh Shampoo every k steps”

## Phase 5: Explicit State Init and Precision

Problem:
- State initialization and storage dtype are hard-coded in the backend.

Deliverables:
- Add init controls such as `init zero`, `init eye`, `init const(c)`
- Add storage precision controls such as fp32/bf16 per state class

## Phase 6: Richer Operator Library

Problem:
- The current algebra still under-specifies structured optimizer families.

Deliverables:
- Add row/col RMS and max reductions
- Add block/tiled primitives
- Add low-rank / sketch / projection helpers where practical

## Current Status

- Phase 1 is implemented in the compiler in this iteration.
- Phase 2 is implemented: internal tensor kinds now distinguish full / row / col / left-square / right-square states.
- Phase 3 is implemented: `state_scalar` and `global_state_scalar` are supported, and evaluator memory accounting includes them.
- Phase 4 is implemented: `%`, `//`, `not`, `and`, `or`, and `where` are available for scheduling / branching.
- Phase 5 is implemented: state init and dtype are configurable through `meta *_state_init`, `meta *_state_dtype`, and `meta mat_state_scale`.
- Phase 6 is implemented in practical form: row/col RMS, max, min, block/tiled reductions, low-rank/sketch helpers, and projection helpers are available in the DSL backend.
