# Curated seed: projected low-rank Shampoo sketch

DSL = """
meta kind = Mat2D
hparam lr       = 0.005
hparam beta1    = 0.95
hparam beta2    = 0.999
hparam rank     = 32

state m = beta1 * m + (1 - beta1) * grad
state_mat L = beta2 * L + (1 - beta2) * (grad @ T(grad))
P = project_psd(L)
P_lr = low_rank(P, rank)
update = block_inv_sqrt(P_lr) @ m
"""
