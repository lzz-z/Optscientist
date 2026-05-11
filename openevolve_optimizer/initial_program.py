# ===========================================================================
# DSL Optimizer Program — evolved by OpenEvolve
# ===========================================================================
# RULES FOR THE LLM:
#   1. Only modify the DSL text inside the triple-quoted DSL string.
#   2. Keep the triple-quoted DSL string wrapper exactly as-is.
#   3. Do NOT add Python code outside the string.
#   4. The DSL will be compiled → PyTorch optimizer and evaluated in fixed-step
#      multiscale stages: 49.8M -> 96.0M -> 201.1M -> 514.3M.
# ===========================================================================
# SEARCH GOAL:
#   Find optimizers that are robust across model scale, not just good on one
#   small model. Candidates are first filtered on 49.8M, then promoted upward.
#   Favor structures that should transfer from 49.8M to 514.3M.
#
# PRIORITY directions in the expanded DSL search space:
#   - Nesterov + polar lookahead
#   - Reduced row/col states via state_row/state_col + row_mean/col_mean
#   - Scalar state / staged scaling
#   - Reproducible Magma / module-SkipUpdate via state_block + block_cossim + block_mask
#   - Explicit masking meta: meta mask_seed, meta block_mask_granularity = module
#   - Block/tiled preconditioners
#   - Low-rank / sketch / PSD-projected preconditioners
# ===========================================================================

DSL = """
meta kind = Mat2D
hparam lr       = 0.02
hparam momentum = 0.95

state m = momentum * m + (1 - momentum) * grad
update = polar(m)
"""
