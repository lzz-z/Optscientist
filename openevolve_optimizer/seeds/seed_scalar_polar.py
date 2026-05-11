# Curated seed: scalar trust-ratio style adaptive Muon

DSL = """
meta kind = Mat2D
meta bias_correction = false
hparam lr       = 0.02
hparam beta1    = 0.95
hparam beta2    = 0.99

state m = beta1 * m + (1 - beta1) * grad
state_scalar s = beta2 * s + (1 - beta2) * rms(square(m))
update = polar(m) / (sqrt(s) + eps)
"""
