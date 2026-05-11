# Historical top seed imported from pareto_opt
# Source rank: rank_088__oe_20260324_051009
# combined_score: 1.412383
# val_bpb: 1.087617
# opt_state_mem_mb: 94.869140625
# n_states: 5.0

DSL = """
# Evolved optimizer combining Fisher preconditioning, Nesterov momentum, and enhanced spectral direction with improved MAGMA masking

meta kind = Mat2D
meta mask_seed = 42
meta block_mask_granularity = module
hparam lr       = 0.005
hparam momentum = 0.95
hparam beta2    = 0.999
hparam gamma    = 0.01
hparam kappa    = 0.3

state m = momentum * m + (1 - momentum) * grad
# Fisher diagonal preconditioning for natural gradient approximation
state v = beta2 * v + (1 - beta2) * square(grad)
fisher_precond = fisher_diag(v, eps)
# Preconditioned nesterov momentum for better convergence properties
nesterov_m = momentum * m + (1 - momentum) * grad
precond_nesterov = fisher_precond * nesterov_m
# Row/column normalization for adaptive scaling
state_row r = beta2 * r + (1 - beta2) * row_rms(square(m))
state_col c = beta2 * c + (1 - beta2) * col_rms(square(m))
# Enhanced spectral direction with Fisher preconditioning
spectral_dir = col_norm(polar(precond_nesterov))
# Enhanced MAGMA-style block similarity tracking for adaptive masking
state_block sim[16, 16] = beta2 * sim + (1 - beta2) * sigmoid(block_cossim(spectral_dir, grad, 16, 16) / 0.3)
# Adaptive threshold with dynamic scaling for better sparsity control
grad_norm = norm(grad)
adaptive_threshold = gamma * sim * (1.0 + kappa * log(1.0 + grad_norm / (norm(spectral_dir) + eps)))
# Apply MAGMA-style block masking with reproducible RNG
mask = block_mask(spectral_dir, adaptive_threshold, p_rows, p_cols)
# Final update with adaptive scaling and masking
update = mask * spectral_dir / (sqrt(r) + eps) / (sqrt(c) + eps)
"""
