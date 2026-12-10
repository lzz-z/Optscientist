hparam lr = 0.02
hparam beta1 = 0.95
meta kind = Mat2D
meta bias_correction = false

warmup = sigmoid((step - 50) / 25)
beta_eff = beta1 * warmup
state m = beta_eff * m + (1 - beta_eff) * grad
base = nesterov(m, grad, beta1)
D = polar(base)
x = D * rsqrt(row_mean(square(D)) + eps)
x = x * rsqrt(col_mean(square(x)) + eps)
corr = norm(D) / (norm(x) + eps)
update = x * corr
