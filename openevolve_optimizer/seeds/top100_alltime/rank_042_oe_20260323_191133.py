# Historical top seed imported from pareto_opt
# Source rank: rank_042__oe_20260323_191133
# combined_score: 1.412903
# val_bpb: 1.087097
# opt_state_mem_mb: 130.67594146728516
# n_states: 4.0

DSL = """
# Unexplored: Enhanced MAGMA + Nesterov + Shampoo with Simplified Feedback and Better Blending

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
state_scalar s = beta2 * s + (1 - beta2) * rms(square(m))
state_block mask_state[8, 8] = 0.9 * mask_state + 0.1 * sigmoid(block_cossim(m, grad, 8, 8) / tau)

# Nesterov momentum for better convergence properties
nesterov_m = nesterov(m, grad, beta1)
nesterov_update = polar(nesterov_m)

# Shampoo + momentum approach for better preconditioning
shampoo_update = block_inv_sqrt(L) @ m
shampoo_polar = polar(shampoo_update)

# Simplified sign-agreement guided blending - focus on direct sign agreement
sa = sign_agree(m, grad)
# Use direct sign agreement as blend weight without scalar feedback for simplicity
blend_weight = sa
base_update = blend_weight * nesterov_update + (1 - blend_weight) * shampoo_polar

# Adaptive scaling with simpler scalar state feedback
scale_factor = 1.0 + 0.6 * sigmoid(s / 0.1)
scaled_update = base_update / clip(scale_factor, gamma)

# Simplified MAGMA-style masking with primary feedback only
primary_mask = mask_state
update = primary_mask * scaled_update
"""
