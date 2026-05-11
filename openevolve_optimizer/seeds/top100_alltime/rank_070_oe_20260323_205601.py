# Historical top seed imported from pareto_opt
# Source rank: rank_070__oe_20260323_205601
# combined_score: 1.412643
# val_bpb: 1.087357
# opt_state_mem_mb: 130.1220703125
# n_states: 3.0

DSL = """
# Unexplored: Enhanced MAGMA + Shampoo + RowNorm + Sign-Agreement with refined blending and scaling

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

# Use row-normalized momentum for better conditioning
row_norm_m = row_norm(m)
row_norm_update = polar(row_norm_m)

# Enhanced sign-agreement guided blending with momentum alignment feedback
sa = sign_agree(m, grad)
sa_momentum = sign_agree(m, row_norm_m)
combined_sa = (sa + sa_momentum) / 2
# Use sharper transition for more decisive blending
blend_weight = sigmoid(3.0 * (combined_sa - 0.5))
base_update = blend_weight * shampoo_update + (1 - blend_weight) * row_norm_update

# Refined adaptive scaling with momentum magnitude and sign agreement
momentum_rms = rms(square(m))
sa_enhancement = sigmoid(2.0 * (sa - 0.5))
# More aggressive scaling with stronger sign agreement influence
scale_factor = 1.0 + 0.4 * sigmoid(momentum_rms / 0.1) * sa_enhancement
scaled_update = base_update / clip(scale_factor, gamma)

# Enhanced MAGMA-style masking with multi-feedback mechanism
primary_mask = mask_state
# Feedback from scaled update vs original gradient
grad_align = block_cossim(scaled_update, grad, 16, 16)
# Additional feedback from scaled update vs row-normalized momentum
row_align = block_cossim(scaled_update, row_norm_update, 16, 16)
# Combine feedback signals for better update selection
final_mask = primary_mask * sigmoid(grad_align / 0.15) * sigmoid(row_align / 0.1)
update = final_mask * scaled_update
"""
