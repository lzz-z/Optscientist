# Historical top seed imported from pareto_opt
# Source rank: rank_064__oe_20260324_024504
# combined_score: 1.412739
# val_bpb: 1.087261
# opt_state_mem_mb: 130.67578125
# n_states: 3.0

DSL = """
# Unexplored: Enhanced MAGMA + Nesterov + Shampoo with Improved Blending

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

# Nesterov momentum with polar refinement for better convergence
nesterov_m = nesterov(m, grad, beta1)
nesterov_update = polar(nesterov_m)

# Shampoo + momentum approach for better preconditioning
shampoo_update = block_inv_sqrt(L) @ m
shampoo_polar = polar(shampoo_update)

# Enhanced sign-agreement guided blending with better weighting
sa = sign_agree(m, grad)
# Use a softer blend that adapts based on both sign agreement and magnitude
blend_weight = sa * 0.7 + 0.3 * (1.0 - clip(rms(square(m)) / 0.05, 0.0, 1.0))
base_update = blend_weight * nesterov_update + (1 - blend_weight) * shampoo_polar

# Adaptive scaling using gradient RMS with better bounds
scale_factor = 1.0 + 0.5 * sigmoid(rms(square(m)) / 0.1)
scaled_update = base_update / clip(scale_factor, gamma)

# Enhanced MAGMA-style masking with better feedback integration
primary_mask = mask_state
update = primary_mask * scaled_update
"""
