# Historical top seed imported from pareto_opt
# Source rank: rank_059__oe_20260323_203941
# combined_score: 1.412831
# val_bpb: 1.087169
# opt_state_mem_mb: 130.67578125
# n_states: 3.0

DSL = """
# Unexplored: Clean MAGMA + Fisher + Sign-Agreement with Row-Norm

meta kind = Mat2D
meta mask_seed = 123
meta block_mask_granularity = module
hparam lr       = 0.02
hparam beta1    = 0.95
hparam beta2    = 0.999
hparam gamma    = 0.1
hparam tau      = 0.1

state m = beta1 * m + (1 - beta1) * grad
state_mat L = beta2 * L + (1 - beta2) * (grad @ T(grad))
state_block mask_state[8, 8] = 0.9 * mask_state + 0.1 * sigmoid(block_cossim(m, grad, 8, 8) / tau)

# Fisher diagonal preconditioning for natural gradient approximation
fisher_precond = fisher_diag(square(m), eps)

# Nesterov momentum with polar refinement
nesterov_m = nesterov(m, grad, beta1)
nesterov_update = polar(nesterov_m)

# Shampoo + momentum approach for better preconditioning
shampoo_update = block_inv_sqrt(L) @ m
shampoo_polar = polar(shampoo_update)

# Sign-agreement guided blending between polar updates
sa = sign_agree(m, grad)
base_update = sa * nesterov_update + (1 - sa) * shampoo_polar

# Row-normalized adaptive scaling for better stability
row_norm_m = row_norm(m)
scale_factor = 1.0 + 0.5 * sigmoid(rms(square(m)) / 0.1)
scaled_update = base_update / clip(scale_factor, gamma)

# Simplified MAGMA-style masking with primary feedback
primary_mask = mask_state
update = primary_mask * scaled_update
"""
