# Curated seed: reproducible module-level MAGMA with compressed block state

DSL = """
meta kind = Mat2D
meta bias_correction = false
meta mask_seed = 123
meta block_mask_granularity = module
hparam lr       = 1e-3
hparam beta1    = 0.95
hparam beta2    = 0.99
hparam tau      = 0.2
hparam tile     = 16
hparam p        = 0.5

state m = beta1 * m + (1 - beta1) * grad
state v = beta2 * v + (1 - beta2) * square(grad)
state_block s[tile, tile] = 0.9 * s + 0.1 * sigmoid(block_cossim(m, grad, tile, tile) / tau)
base = m / (sqrt(v) + eps)
mask = block_mask(base, p, tile, tile)
update = s * mask * base
"""
