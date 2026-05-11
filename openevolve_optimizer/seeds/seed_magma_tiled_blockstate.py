# Curated seed: Magma over tiled RMS-normalized momentum

DSL = """
meta kind = Mat2D
meta bias_correction = false
meta mask_seed = 123
meta block_mask_granularity = module
hparam lr       = 0.005
hparam beta1    = 0.95
hparam tau      = 0.2
hparam tile     = 16
hparam p        = 0.5

state m = beta1 * m + (1 - beta1) * grad
state_block s[tile, tile] = 0.9 * s + 0.1 * sigmoid(block_cossim(m, grad, tile, tile) / tau)
tile_stat = block_rms(m, tile, tile)
base = row_norm(m / (tile_stat + eps))
mask = block_mask(base, p, tile, tile)
update = s * mask * base
"""
