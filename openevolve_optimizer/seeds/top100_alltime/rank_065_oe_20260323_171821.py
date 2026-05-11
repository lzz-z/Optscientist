# Historical top seed imported from pareto_opt
# Source rank: rank_065__oe_20260323_171821
# combined_score: 1.412719
# val_bpb: 1.087281
# opt_state_mem_mb: 130.67594146728516
# n_states: 4.0

DSL = """
# Unexplored: Nesterov + Polar Lookahead with Enhanced MAGMA Masking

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

# Blend between nesterov and shampoo with sign-agreement gating
sa = sign_agree(m, grad)
blend_weight = sa
base_update = blend_weight * nesterov_update + (1 - blend_weight) * shampoo_polar

# Adaptive scaling using scalar state with better control
scale_factor = 1.0 + 0.5 * sigmoid(s / 0.1)
scaled_update = base_update / clip(scale_factor, gamma)

# Enhanced MAGMA-style masking with improved feedback
primary_mask = mask_state
# Multi-source feedback for better masking decisions
align_feedback = block_cossim(scaled_update, grad, 8, 8)
# Include consistency with nesterov direction
nesterov_consistency = block_cossim(scaled_update, nesterov_update, 8, 8)
# Weighted combination of feedback signals
combined_feedback = 0.7 * align_feedback + 0.3 * nesterov_consistency
final_mask = primary_mask * sigmoid(combined_feedback / 0.15)
update = final_mask * scaled_update
"""
