"""
run_baselines_parallel.py
并行在 GPU 1-6 上运行 6 种 baseline，结果汇总到 experiments/baselines/ 目录。
GPU 0 留给 DSL agent 训练，GPU 4-7 留给 vLLM。
"""
import os, sys, json, time, subprocess
from pathlib import Path

WORK_DIR     = Path(__file__).resolve().parent.parent
RESULTS_DIR  = WORK_DIR / "experiments" / "baselines"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# 6 种优化器 → GPU 分配（1-6）
BASELINES = [
    ("adamw",   1),
    ("sgd_mom", 2),
    ("lion",    3),
    ("muon",    4),
    ("sophia",  5),
    ("adagrad", 6),
]

env_base = os.environ.copy()
env_base["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
env_base["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

procs = {}
for opt_name, gpu_id in BASELINES:
    out_json = str(RESULTS_DIR / f"{opt_name}.json")
    log_path = str(RESULTS_DIR / f"{opt_name}.log")
    env = env_base.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    cmd = [
        sys.executable, "-m", "uv", "run",
        str(WORK_DIR / "trainers" / "train_baseline.py"),
        "--opt", opt_name,
        "--out", out_json,
    ]
    # 用 uv run 方式
    cmd = ["uv", "run",
           str(WORK_DIR / "trainers" / "train_baseline.py"),
           "--opt", opt_name,
           "--out", out_json]

    log_f = open(log_path, "w")
    p = subprocess.Popen(cmd, stdout=log_f, stderr=log_f,
                         cwd=str(WORK_DIR), env=env)
    procs[opt_name] = (p, log_f, out_json)
    print(f"[run] 启动 {opt_name:10s}  GPU={gpu_id}  PID={p.pid}  log={log_path}")

print(f"\n[run] 等待全部 {len(procs)} 个实验完成 ...")
t0 = time.time()

while True:
    done = {name: p.poll() is not None for name, (p, _, _) in procs.items()}
    finished = [n for n, d in done.items() if d]
    running  = [n for n, d in done.items() if not d]
    elapsed  = time.time() - t0
    print(f"\r[run] {elapsed:5.0f}s  完成: {finished}  运行中: {running}    ", end="", flush=True)
    if all(done.values()):
        break
    time.sleep(15)

print()
for _, (_, log_f, _) in procs.items():
    log_f.close()

# 汇总结果
print("\n" + "="*70)
print(f"{'优化器':<12} {'val_bpb':<10} {'states':<8} {'opt_mem(MB)':<14} {'mfu%':<8} {'tokens_M'}")
print("-"*70)
results = {}
for opt_name, (p, _, out_json) in procs.items():
    rc = p.returncode
    if rc != 0:
        print(f"{opt_name:<12} FAILED (rc={rc})")
        continue
    try:
        with open(out_json) as f:
            d = json.load(f)
        results[opt_name] = d
        print(f"{opt_name:<12} {d['val_bpb']:<10.4f} {d['n_matrix_states']:<8} "
              f"{d['opt_state_mem_mb']:<14.1f} {d['mfu_percent']:<8.2f} {d['total_tokens_M']:.1f}")
    except Exception as e:
        print(f"{opt_name:<12} ERROR reading results: {e}")

# 写汇总 JSON
summary_path = str(RESULTS_DIR / "summary.json")
with open(summary_path, "w") as f:
    json.dump(results, f, indent=2)
print(f"\n[run] 汇总写入: {summary_path}")
print("[run] 完成！运行 python plot_opt_state_pareto.py 更新 Pareto 图。")
