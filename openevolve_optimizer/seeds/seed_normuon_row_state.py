# Curated seed: NorMuon-style reduced row state with staged scaling

DSL = """
meta kind = Mat2D
meta bias_correction = false
hparam lr       = 0.02
hparam beta1    = 0.95
hparam beta2    = 0.999

state m = beta1 * m + (1 - beta1) * grad
state_row s = beta2 * s + (1 - beta2) * row_mean(square(m))
lookahead = nesterov(m, grad, beta1)
U = polar(lookahead)
step_size = rsqrt(s)
scaled = U * step_size
correction = norm(U) / (norm(scaled) + eps)
update = scaled * correction
"""
