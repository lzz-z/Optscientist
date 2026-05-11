# Historical top seed imported from pareto_opt
# Source rank: rank_034__oe_20260323_171729
# combined_score: 1.413039
# val_bpb: 1.086961
# opt_state_mem_mb: 130.1220703125
# n_states: 3.0

DSL = """
# Unexplored: Enhanced MAGMA + Shampoo + Polar Momentum with simplified blending and focused scaling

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

# Use simple polar momentum for cleaner dynamics
polar_m = polar(m)

# Simpler sign-agreement guided blending
sa = sign_agree(m, grad)
# Moderate transition for better stability
blend_weight = sigmoid(3.0 * (sa - 0.5))
base_update = blend_weight * shampoo_update + (1 - blend_weight) * polar_m

# Simplified adaptive scaling using just momentum magnitude
momentum_rms = rms(square(m))
scale_factor = 1.0 + 0.4 * sigmoid(momentum_rms / 0.1)
scaled_update = base_update / clip(scale_factor, gamma)

# Streamlined MAGMA-style masking with primary feedback
primary_mask = mask_state
# Feedback from scaled update vs original gradient for update selection
grad_align = block_cossim(scaled_update, grad, 16, 16)
final_mask = primary_mask * sigmoid(grad_align / 0.15)
update = final_mask * scaled_update
"""
