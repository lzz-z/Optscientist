# Curated seed: tiled/block preconditioned momentum

DSL = """
meta kind = Mat2D
hparam lr       = 0.01
hparam beta1    = 0.95
hparam tile     = 16

state m = beta1 * m + (1 - beta1) * grad
tile_stat = block_rms(m, tile, tile)
update = row_norm(m / (tile_stat + eps))
"""
