# Optimizer Design Space and DSL Specification

This document defines the **design space of neural network optimizers** and a **strongly-typed DSL** used for automatic optimizer discovery.

It is intended to guide a coding agent that generates optimizers for Transformer pretraining experiments in nanochat.

---

# Part I — Unified Optimizer Design Space

## 1. General Update Equation

All gradient-based optimizers can be written as:

θ_{t+1} = θ_t - η_t · U_t

where

- θ_t : parameters
- η_t : learning rate
- U_t : update direction

The optimizer design problem reduces to constructing U_t.

---

## 2. Modular Decomposition

We decompose the update into four components:

U_t = Direction × Scale × Precondition + Regularization

More precisely:

U_t = D(g_t, s_t) ⊙ S(g_t, s_t) ⊙ P(g_t, s_t) + R(θ_t)

where

- g_t = ∇θ L
- s_t = optimizer state
- D = direction module
- S = scaling module
- P = precondition module
- R = regularization module

---

# 3. Direction Module

The direction determines the search direction.

### Common Direction Forms

Raw Gradient

D_t = g_t

Momentum

m_t = β m_{t-1} + (1-β) g_t  
D_t = m_t

Sign-based direction (Lion)

D_t = sign(m_t)

Normalized gradient

D_t = g_t / ||g_t||

Gradient difference

D_t = g_t - g_{t-1}

Second-order direction

D_t = H^{-1} g_t

---

# 4. Scaling Module

Scaling determines the step magnitude.

Common forms:

Constant scaling

S_t = 1

RMS scaling

S_t = 1 / (sqrt(v_t) + ε)

Adaptive second moment

v_t = β₂ v_{t-1} + (1-β₂) g_t²

Norm-based scaling

S_t = 1 / (||g_t|| + ε)

Signal-to-noise scaling

S_t = m_t / sqrt(v_t)

Curvature-based scaling (Sophia)

S_t = 1 / h_t

---

# 5. Preconditioning Module

Preconditioning transforms the update geometry.

## Diagonal Preconditioning

P_t = diag(p_t)

Examples

- Adam
- RMSProp
- Adagrad

---

## Block Preconditioning

P_t = blockdiag(H₁⁻¹, H₂⁻¹, ...)

Example

Shampoo

---

## Kronecker Preconditioning

H⁻¹ ≈ A⁻¹ ⊗ B⁻¹

Example

K-FAC

---

## Matrix Whitening

Used by Muon:

U ← polar(U)

which normalizes singular values.

---

# 6. Regularization Module

Examples:

L2 regularization

R_t = λ θ_t

Decoupled weight decay

θ_{t+1} = (1 − ηλ) θ_t − η U_t

Gradient clipping

||U_t|| ≤ c

---

# 7. State Space

Optimizers maintain state variables:

- first moment m_t
- second moment v_t
- curvature estimates
- gradient history

State shapes may be

- scalar
- vector
- matrix

---

# 8. Granularity of Updates

Updates may operate at different levels.

| Level | Example |
|------|------|
| Parameter | Adam |
| Tensor | Muon |
| Layer | LAMB |
| Global | Trust-region |

---

# Part II — Canonical Optimizer Formulas

This section lists the formulas of widely used optimizers.

---

## SGD

θ_{t+1} = θ_t − η g_t

---

## Momentum SGD

m_t = β m_{t-1} + g_t  
θ_{t+1} = θ_t − η m_t

---

## Nesterov Momentum

m_t = β m_{t-1} + g_t  

θ_{t+1} = θ_t − η (β m_t + g_t)

---

## Adagrad

v_t = v_{t-1} + g_t²  

θ_{t+1} = θ_t − η g_t / (sqrt(v_t) + ε)

---

## RMSProp

v_t = β v_{t-1} + (1-β) g_t²  

θ_{t+1} = θ_t − η g_t / (sqrt(v_t) + ε)

---

## Adam

m_t = β₁ m_{t-1} + (1-β₁) g_t  

v_t = β₂ v_{t-1} + (1-β₂) g_t²  

m̂_t = m_t / (1 − β₁ᵗ)  

v̂_t = v_t / (1 − β₂ᵗ)

θ_{t+1} = θ_t − η m̂_t / (sqrt(v̂_t) + ε)

---

## AdamW

θ_{t+1} = (1 − ηλ) θ_t − η m̂_t / (sqrt(v̂_t) + ε)

---

## Lion

m_t = β₁ m_{t-1} + (1-β₁) g_t  

θ_{t+1} = θ_t − η sign(m_t)

---

## Muon

Muon orthogonalizes the gradient matrix:

U = NewtonSchulz(G)

W_{t+1} = W_t − η U

---

## Shampoo

G_t = Σ g_i g_i^T

W_{t+1} = W_t − η G_t^{-1/2} g_t H_t^{-1/2}

---

## Sophia

h_t ≈ diag(Hessian)

θ_{t+1} = θ_t − η m_t / (h_t + ε)

---

# Part III — Strongly Typed Optimizer DSL

The optimizer DSL defines a restricted language for generating optimizers.

---

## 1. Type System

Types

Param[T]  
Grad[T]  
State[T]  
Scalar  
Matrix[T]

---

## 2. Grammar

UpdateExpr ::=

ScaleExpr ⊙ DirectionExpr  
PrecondExpr(DirectionExpr)  
UpdateExpr + RegExpr

---

DirectionExpr ::=

Grad  
Momentum(Grad, β)  
Sign(DirectionExpr)  
Normalize(DirectionExpr)  
EMA(DirectionExpr, β)

---

ScaleExpr ::=

1  
1/(sqrt(v)+ε)  
1/(||g||+ε)

---

PrecondExpr ::=

Identity  
Diag(v)  
MatrixInverse(H)  
Kronecker(A,B)

---

RegExpr ::=

λ Param  
Clip(Update,c)

---

## 3. Typing Rules

All operators must preserve tensor shape.

Final constraint:

UpdateExpr : Grad[T]

---

## 4. State Declaration

state m : Grad[T]  
state v : Grad[T]  
state H : Matrix[T]

---

## 5. Example: Adam in DSL

state m = EMA(grad, β1)  
state v = EMA(grad², β2)

update = m / (sqrt(v) + ε)

---

## 6. Example: Lion in DSL

state m = EMA(grad, β1)

update = sign(m)

---

## 7. Search Space

A candidate optimizer is defined as a DSL program P.

The optimizer discovery problem becomes

argmax_P Reward(P)

subject to typing constraints.

---

End of specification.

---

# Part III — Current DSL Coverage

The DSL now supports the key missing structures needed for Muon/NorMuon-style designs:

- Nesterov lookahead via `nesterov(m, grad, beta)`
- Reduced-dimension persistent states via `state_row` and `state_col`
- Compressed block-grid persistent states via `state_block s[br, bc] = ...`
- Dimension-wise reductions that keep structure via `row_mean`, `col_mean`, `row_var`, `col_var`
- Higher-quality Muon orthogonalization via Polar Express coefficients inside `polar()`
- Multi-stage update pipelines via bare temporary assignments, e.g. `tmp = ...` followed by later reuse

Example sketch:

```dsl
meta kind = Mat2D
hparam lr = 0.02
hparam beta1 = 0.95
hparam beta2 = 0.999

state m = beta1 * m + (1 - beta1) * grad
state_row s = beta2 * s + (1 - beta2) * row_mean(square(m))
lookahead = nesterov(m, grad, beta1)
U = polar(lookahead)
scaled = U * rsqrt(s)
correction = norm(U) / (norm(scaled) + eps)
update = scaled * correction
```


## Backend Semantics Controls

The compiler backend supports optional metadata to control legacy safety behavior:

- `meta bias_correction = true|false`
- `meta decoupled_wd = true|false`
- `meta sanitize_update = true|false`
- `meta clip_update_rms = true|false`
- `meta max_update_rms = <float>`

These controls are compile-time switches. If omitted, the backend keeps its legacy-safe defaults.

Additional current DSL coverage:

- Persistent scalar state via `state_scalar`
- Optimizer-wide scalar state via `global_state_scalar`
- Shape-aware logic/scheduling primitives via `%`, `//`, `not`, `and`, `or`, and `where`
- Explicit state storage controls via `meta *_state_dtype`, `meta *_state_init`, and `meta mat_state_scale`
- Richer structured reductions via `row_rms`, `col_rms`, `row_max`, `col_max`, `row_min`, and `col_min`
- Block/tiled structured statistics via `block_mean`, `block_rms`, `block_max`, and `block_min`
- Low-rank and sketching helpers via `low_rank` and `sketch`
- Projection helpers via `project_psd`, `project_fro`, `triu`, `tril`, and `trace`
- MAGMA / SkipUpdate-style stochastic masking via `sigmoid`, `cossim`, `block_cossim`, and `block_mask`
- Reproducible and module-granular masking via `meta mask_seed = <int>` and `meta block_mask_granularity = block|module`

See also: `dsl_design_roadmap.md` for the prioritized multi-phase expansion plan.

Example sketch for MAGMA-style masking:

```dsl
meta kind = Mat2D
hparam tau  = 0.2
hparam tile = 16
hparam p    = 0.5
meta mask_seed = 123
meta block_mask_granularity = module
state m = beta1 * m + (1 - beta1) * grad
state v = beta2 * v + (1 - beta2) * square(grad)
state_block s[tile, tile] = 0.9 * s + 0.1 * sigmoid(block_cossim(m, grad, tile, tile) / tau)
base = grad / (sqrt(v) + eps)
mask = block_mask(base, p, tile, tile)
update = s * mask * base
```

In the current training harness, `block_mask_granularity = module` means one Bernoulli sample per parameter matrix. This lets the search explore coarse skip-update behavior in addition to per-block masking while remaining reproducible with `meta mask_seed`.
