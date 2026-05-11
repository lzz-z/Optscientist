# Historical top seed imported from pareto_opt
# Source rank: rank_041__oe_20260323_222913
# combined_score: 1.412926
# val_bpb: 1.087074
# opt_state_mem_mb: 130.67594146728516
# n_states: 4.0

DSL = """
# Unexplored: Simplified MAGMA + Shampoo + Sign-Agreement with clean feedback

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

# Apply Shampoo preconditioning with polar refinement
preconditioned = block_inv_sqrt(L) @ m
shampoo_update = polar(preconditioned)

# Use polar momentum for cleaner dynamics
polar_m = polar(m)

# Simple sign-agreement guided blending - direct weighting
sa = sign_agree(m, grad)
base_update = sa * shampoo_update + (1 - sa) * polar_m

# Adaptive scaling using scalar state with cleaner control
scale_factor = 1.0 + 0.5 * sigmoid(s / 0.1)
scaled_update = base_update / clip(scale_factor, gamma)

# Clean MAGMA-style masking with primary feedback only
primary_mask = mask_state
update = primary_mask * scaled_update
"""
