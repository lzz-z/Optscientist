# Historical top seed imported from pareto_opt
# Source rank: rank_018__oe_20260319_121815
# combined_score: 1.413689
# val_bpb: 1.086311
# opt_state_mem_mb: 93.841552734375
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
