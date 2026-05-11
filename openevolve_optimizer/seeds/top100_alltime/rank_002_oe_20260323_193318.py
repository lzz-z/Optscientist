# Historical top seed imported from pareto_opt
# Source rank: rank_002__oe_20260323_193318
# combined_score: 1.414618
# val_bpb: 1.085382
# opt_state_mem_mb: 130.67594146728516
# n_states: 4.0

DSL = """
# Unexplored: Simplified MAGMA + Nesterov + Shampoo with Sign-Agreement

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

# Use nesterov momentum for better convergence properties
nesterov_m = nesterov(m, grad, beta1)
nesterov_update = polar(nesterov_m)

# Simple sign-agreement guided blending - focus on direct sign agreement
sa = sign_agree(m, grad)
blend_weight = sa
base_update = blend_weight * nesterov_update + (1 - blend_weight) * shampoo_update

# Adaptive scaling using scalar state
scale_factor = 1.0 + 0.5 * sigmoid(s / 0.1)
scaled_update = base_update / clip(scale_factor, gamma)

# Simplified MAGMA-style masking with primary feedback only
primary_mask = mask_state
update = primary_mask * scaled_update
"""
