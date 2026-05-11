# Curated seed: Nesterov Muon

DSL = """
meta kind = Mat2D
meta bias_correction = false
hparam lr       = 0.02
hparam beta1    = 0.95

state m = beta1 * m + (1 - beta1) * grad
update = polar(nesterov(m, grad, beta1))
"""
