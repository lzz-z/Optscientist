# Historical top seed imported from pareto_opt
# Source rank: rank_066__oe_20260323_113007
# combined_score: 1.412708
# val_bpb: 1.087292
# opt_state_mem_mb: 130.1220703125
# n_states: 3.0

DSL = """
# Unexplored: Simplified MAGMA + Shampoo + Polar Momentum with enhanced sign-agreement and adaptive scaling

meta kind = Mat2D
meta mask_seed = 123
meta block_mask_granularity = module
hparam lr       = 0.02
hparam beta1    = 0.95
hparam beta2    = 0.999
hparam gamma    = 0.1
hparam tau      = 0.15

state m = beta1 * m + (1 - beta1) * grad
state_mat L = beta2 * L + (1 - beta2) * (grad @ T(grad))
state_block mask_state[16, 16] = 0.9 * mask_state + 0.1 * sigmoid(block_cossim(m, grad, 16, 16) / tau)

# Apply Shampoo preconditioning with polar refinement
preconditioned = block_inv_sqrt(L) @ m
shampoo_update = polar(preconditioned)

# Use simple polar momentum instead of nesterov for cleaner dynamics
polar_m = polar(m)

# Enhanced sign-agreement guided blending with direct feedback
sa = sign_agree(m, grad)
# Use sharper transition for more decisive blending
blend_weight = sigmoid(3.0 * (sa - 0.5))
base_update = blend_weight * shampoo_update + (1 - blend_weight) * polar_m

# Enhanced adaptive scaling using gradient magnitude and sign agreement
grad_rms = rms(square(grad))
sa_enhancement = sigmoid(2.0 * (sa - 0.5))
scale_factor = 1.0 + 0.4 * sigmoid(grad_rms / 0.1) * sa_enhancement
scaled_update = base_update / clip(scale_factor, gamma)

# Simplified MAGMA-style masking with primary feedback
primary_mask = mask_state
# Feedback from scaled update vs original gradient for update selection
grad_align = block_cossim(scaled_update, grad, 16, 16)
# Apply sigmoid thresholding for more selective masking
final_mask = primary_mask * sigmoid(grad_align / 0.15)
update = final_mask * scaled_update
"""
