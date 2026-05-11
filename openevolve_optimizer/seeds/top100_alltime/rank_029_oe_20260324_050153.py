# Historical top seed imported from pareto_opt
# Source rank: rank_029__oe_20260324_050153
# combined_score: 1.413238
# val_bpb: 1.086762
# opt_state_mem_mb: 130.1220703125
# n_states: 3.0

DSL = """
# Unexplored: Simplified MAGMA + Shampoo + RowNorm with focused blending and efficient masking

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

# Direct sign-agreement guided blending between Shampoo and row-normalized momentum
sa = sign_agree(m, grad)
# Use sign agreement as blending weight directly for cleaner dynamics
blend_weight = sa
base_update = blend_weight * shampoo_update + (1 - blend_weight) * row_norm_update

# Simplified adaptive scaling focusing on momentum magnitude with fisher-like component
momentum_rms = rms(square(m))
# Add fisher diagonal scaling for better preconditioning
fisher_comp = fisher_diag(square(m), 1e-6)
fisher_rms = rms(fisher_comp)
scale_factor = 1.0 + 0.3 * sigmoid((momentum_rms + fisher_rms) / 0.1)
scaled_update = base_update / clip(scale_factor, gamma)

# Simplified MAGMA-style masking with primary feedback only
primary_mask = mask_state
# Feedback from scaled update vs original gradient for update selection
grad_align = block_cossim(scaled_update, grad, 16, 16)
final_mask = primary_mask * sigmoid(grad_align / 0.15)
update = final_mask * scaled_update
"""
