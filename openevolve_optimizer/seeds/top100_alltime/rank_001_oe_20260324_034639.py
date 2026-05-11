# Historical top seed imported from pareto_opt
# Source rank: rank_001__oe_20260324_034639
# combined_score: 1.414703
# val_bpb: 1.085297
# opt_state_mem_mb: 130.67578125
# n_states: 3.0

DSL = """
# Unexplored: Simplified MAGMA + Nesterov + Shampoo with Sign-Agreement

meta kind = Mat2D
meta mask_seed = 123
meta block_mask_granularity = module
hparam lr       = 0.02
hparam beta1    = 0.95
hparam beta2    = 0.999
hparam gamma    = 0.1

state m = beta1 * m + (1 - beta1) * grad
state_mat L = beta2 * L + (1 - beta2) * (grad @ T(grad))
state_block mask_state[8, 8] = 0.9 * mask_state + 0.1 * sigmoid(block_cossim(m, grad, 8, 8) / 0.1)

# Apply Shampoo preconditioning with polar refinement
preconditioned = block_inv_sqrt(L) @ m
shampoo_update = polar(preconditioned)

# Use nesterov momentum for better convergence properties
nesterov_m = nesterov(m, grad, beta1)
nesterov_update = polar(nesterov_m)

# Simple sign-agreement guided blending
sa = sign_agree(m, grad)
base_update = sa * nesterov_update + (1 - sa) * shampoo_update

# Basic adaptive scaling using gradient RMS
scale_factor = 1.0 + 0.5 * sigmoid(rms(square(m)) / 0.1)
scaled_update = base_update / clip(scale_factor, gamma)

# Simple MAGMA-style masking with primary feedback only
primary_mask = mask_state
update = primary_mask * scaled_update
"""
