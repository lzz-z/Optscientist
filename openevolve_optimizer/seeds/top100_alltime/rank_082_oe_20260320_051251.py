# Historical top seed imported from pareto_opt
# Source rank: rank_082__oe_20260320_051251
# combined_score: 1.412389
# val_bpb: 1.087611
# opt_state_mem_mb: 94.5
# n_states: 2.0

DSL = """
meta kind = Mat2D
hparam lr       = 0.02
hparam momentum = 0.95
hparam beta2    = 0.999

state m = momentum * m + (1 - momentum) * grad
state v = beta2 * v + (1 - beta2) * square(grad)
update = row_norm(polar(fisher_diag(v, eps) * m))
"""
