# Curated seed: reproducible module-level SkipUpdate over RMSProp base

DSL = """
meta kind = Mat2D
meta bias_correction = false
meta mask_seed = 123
meta block_mask_granularity = module
hparam lr       = 1e-3
hparam beta2    = 0.99
hparam p        = 0.6

state v = beta2 * v + (1 - beta2) * square(grad)
base = grad / (sqrt(v) + eps)
mask = block_mask(base, p, 16, 16)
update = mask * base / p
"""
