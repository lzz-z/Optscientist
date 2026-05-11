"""
单个 DSL baseline worker，被 run_dsl_baselines_parallel.py 的子进程调用。
用法：
  python dsl_baseline_worker.py <gpu_id> <name> <dsl_file> <out_dir>
"""
import json
import os
import sys
import time

gpu_id   = sys.argv[1]
name     = sys.argv[2]
dsl_file = sys.argv[3]   # 包含 DSL 文本的临时文件路径
out_dir  = sys.argv[4]

os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id
os.environ["TRAIN_GPU"] = gpu_id

_WORK_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _WORK_DIR not in sys.path:
    sys.path.insert(0, _WORK_DIR)

from runtime.repo_paths import DSL_COMPILER_DIR, OPENEVOLVE_DIR, ensure_sys_path

ensure_sys_path(OPENEVOLVE_DIR, DSL_COMPILER_DIR, os.path.join(_WORK_DIR, "openevolve_optimizer"))
os.chdir(_WORK_DIR)

import evaluator as ev

t0 = time.time()
try:
    result  = ev.evaluate(dsl_file)
    metrics = result.metrics if hasattr(result, "metrics") else result
    metrics["wall_seconds"] = round(time.time() - t0)
    out = os.path.join(out_dir, f"{name}.json")
    with open(out, "w") as f:
        json.dump(metrics, f, indent=2)
    print(
        f"[{name}] GPU{gpu_id}  val_bpb={metrics['val_bpb']:.4f}  "
        f"n_states={int(metrics.get('n_states', 0))}  "
        f"steps={int(metrics.get('num_steps', 0))}  "
        f"mfu={metrics.get('mfu_percent', 0):.2f}%  "
        f"wall={metrics['wall_seconds']}s",
        flush=True,
    )
except Exception as e:
    out = os.path.join(out_dir, f"{name}.json")
    with open(out, "w") as f:
        json.dump({"error": str(e)}, f, indent=2)
    print(f"[{name}] GPU{gpu_id}  FAILED: {e}", flush=True)
