# Historical top seed imported from pareto_opt
# Source rank: rank_014__oe_20260324_040250
# combined_score: 1.413786
# val_bpb: 1.086214
# opt_state_mem_mb: 130.1220703125
# n_states: 3.0

DSL = """
# Unexplored: Simplified MAGMA + Shampoo + RowNorm with optimized blending and refined masking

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

# Use row-normalized momentum for better conditioning and stability
row_norm_m = row_norm(m)
row_norm_update = polar(row_norm_m)

# Enhanced sign-agreement guided blending with sharper transition
sa = sign_agree(m, grad)
# Use sigmoid with steeper slope for more decisive switching
blend_weight = sigmoid(4.0 * (sa - 0.5))
base_update = blend_weight * shampoo_update + (1 - blend_weight) * row_norm_update

# Simplified adaptive scaling focusing on momentum magnitude
momentum_rms = rms(square(m))
scale_factor = 1.0 + 0.4 * sigmoid(momentum_rms / 0.1)
scaled_update = base_update / clip(scale_factor, gamma)

# Refined MAGMA-style masking with single feedback signal
primary_mask = mask_state
# Feedback from scaled update vs original gradient for update selection
grad_align = block_cossim(scaled_update, grad, 16, 16)
final_mask = primary_mask * sigmoid(grad_align / 0.15)
update = final_mask * scaled_update
"""
