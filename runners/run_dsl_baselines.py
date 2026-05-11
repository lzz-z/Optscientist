"""
用 DSL 框架重新测量所有 6 个基线优化器。
每个优化器创建临时 DSL 程序文件 → 调用 evaluator.evaluate() → 汇总结果。
运行方式：
  cd autoresearch
  TRAIN_GPU=0 uv run run_dsl_baselines.py
"""

import os
import sys
import json
import tempfile
import time

# 路径设置
_WORK_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _WORK_DIR not in sys.path:
    sys.path.insert(0, _WORK_DIR)

from runtime.repo_paths import DSL_COMPILER_DIR, OPENEVOLVE_DIR, ensure_sys_path

_OE_DIR = os.path.join(_WORK_DIR, "openevolve_optimizer")
ensure_sys_path(OPENEVOLVE_DIR, DSL_COMPILER_DIR)

# 切换到 autoresearch 目录（evaluator.py 用相对路径）
os.chdir(_WORK_DIR)
os.environ.setdefault("TRAIN_GPU", "0")
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["TRAIN_GPU"]

# 导入 evaluator
ensure_sys_path(_OE_DIR)
import evaluator as ev

# ── DSL 基线定义 ─────────────────────────────────────────────────────────────
BASELINES = {
    "muon_dsl": {
        "desc": "Muon (polar+momentum) — DSL 框架真实基线",
        "dsl": """\
meta kind = Mat2D
hparam lr       = 0.02
hparam momentum = 0.95

state m = momentum * m + (1 - momentum) * grad
update = polar(m)
""",
    },
    "adamw_dsl": {
        "desc": "AdamW (m/sqrt(v)+eps, decoupled wd)",
        "dsl": """\
meta kind = Mat2D
hparam lr    = 3e-4
hparam beta1 = 0.9
hparam beta2 = 0.999
hparam wd    = 0.1

state m = beta1 * m + (1 - beta1) * grad
state v = beta2 * v + (1 - beta2) * square(grad)
update = m / (sqrt(v) + eps)
""",
    },
    "rmsprop_dsl": {
        "desc": "RMSProp (grad/sqrt(v)) — 对应原 adagrad 基线",
        "dsl": """\
meta kind = Mat2D
hparam lr    = 1e-3
hparam beta2 = 0.999

state v = beta2 * v + (1 - beta2) * square(grad)
update = grad / (sqrt(v) + eps)
""",
    },
    "lion_dsl": {
        "desc": "Lion (sign of interpolated gradient)",
        "dsl": """\
meta kind = Mat2D
hparam lr    = 1e-4
hparam beta1 = 0.9
hparam beta2 = 0.99

state m = beta2 * m + (1 - beta2) * grad
update = sign(beta1 * m + (1 - beta1) * grad)
""",
    },
    "sophia_dsl": {
        "desc": "Sophia (m/clip(h, gamma), h=EMA(grad^2))",
        "dsl": """\
meta kind = Mat2D
hparam lr    = 3e-4
hparam beta1 = 0.9
hparam beta2 = 0.99
hparam gamma = 0.01

state m = beta1 * m + (1 - beta1) * grad
state h = beta2 * h + (1 - beta2) * square(grad)
update = m / clip(h, gamma)
""",
    },
    "sgd_momentum_dsl": {
        "desc": "SGD + momentum (pure momentum, no adaptive scaling)",
        "dsl": """\
meta kind = Mat2D
hparam lr       = 0.02
hparam momentum = 0.9

state m = momentum * m + (1 - momentum) * grad
update = m
""",
    },
}

# ── 运行评估 ─────────────────────────────────────────────────────────────────
WRAPPER_TEMPLATE = """\
# DSL Baseline: {name}
DSL = \"\"\"
{dsl}\"\"\"
"""

results = {}
print("=" * 70)
print("  DSL Framework Baseline Benchmark")
print("  TRAIN_GPU =", os.environ.get("TRAIN_GPU", "0"))
print("=" * 70)

for name, spec in BASELINES.items():
    print(f"\n[{name}] {spec['desc']}")
    print(f"  DSL:\n" + "\n".join("    " + l for l in spec["dsl"].strip().splitlines()))

    # 写临时 program 文件
    prog_content = WRAPPER_TEMPLATE.format(name=name, dsl=spec["dsl"])
    tmp = tempfile.NamedTemporaryFile(
        mode="w", suffix=".py", prefix=f"baseline_{name}_",
        dir=_OE_DIR, delete=False
    )
    tmp.write(prog_content)
    tmp.close()

    t0 = time.time()
    try:
        result = ev.evaluate(tmp.name)
        # 统一解包（可能是 EvaluationResult 或 dict）
        if hasattr(result, "metrics"):
            metrics = result.metrics
        else:
            metrics = result
        elapsed = time.time() - t0
        results[name] = metrics
        print(f"  → val_bpb={metrics['val_bpb']:.4f}  "
              f"combined={metrics['combined_score']:.4f}  "
              f"n_states={metrics.get('n_states', '?'):.0f}  "
              f"steps={metrics.get('num_steps', '?'):.0f}  "
              f"mfu={metrics.get('mfu_percent', '?'):.2f}%  "
              f"wall={elapsed:.0f}s")
    except Exception as exc:
        print(f"  ✗ FAILED: {exc}")
        results[name] = {"error": str(exc)}
    finally:
        os.unlink(tmp.name)

# ── 汇总输出 ─────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("  RESULTS SUMMARY")
print("=" * 70)
print(f"{'Optimizer':<22} {'val_bpb':>8} {'n_states':>9} {'steps':>7} {'mfu%':>6}")
print("-" * 70)

# 原生基线对比（来自 baselines/summary.json）
native = {
    "muon_native":    (1.0862, 1, 541, 14.93),
    "adamw_native":   (1.2572, 2, 574, 15.85),
    "adagrad_native": (1.3459, 1, 575, 15.87),
    "lion_native":    (1.4231, 1, 562, 15.52),
    "sophia_native":  (1.4706, 2, 570, 15.74),
    "sgd_mom_native": (1.6706, 1, 570, 15.73),
}

sorted_results = sorted(
    [(n, r) for n, r in results.items() if "val_bpb" in r],
    key=lambda x: x[1]["val_bpb"]
)
for name, m in sorted_results:
    print(f"  {name:<20} {m['val_bpb']:>8.4f} {m.get('n_states', 0):>9.0f} "
          f"{m.get('num_steps', 0):>7.0f} {m.get('mfu_percent', 0):>6.2f}%")

print()
print("  Native PyTorch baselines (for reference, ~540 steps / 5 min):")
for k, (bpb, ns, steps, mfu) in native.items():
    print(f"  {k:<20} {bpb:>8.4f} {ns:>9} {steps:>7} {mfu:>6.2f}%")

# 保存 JSON
out_path = os.path.join(_WORK_DIR, "experiments", "baselines", "dsl_baselines.json")
os.makedirs(os.path.dirname(out_path), exist_ok=True)
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)
print(f"\n  Results saved to: {out_path}")
