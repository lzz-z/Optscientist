# DSL Baseline: muon_dsl
DSL = """
meta kind = Mat2D
hparam lr       = 0.02
hparam momentum = 0.95

state m = momentum * m + (1 - momentum) * grad
update = polar(m)
"""
