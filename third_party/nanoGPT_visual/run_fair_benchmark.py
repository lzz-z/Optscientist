"""
公平基准测试脚本：baseline + 新设计优化器使用完全相同的训练条件

实验配置（与 opt1-opt5 完全一致）:
  - dataset:    shakespeare_char
  - batch_size: 64, block_size: 256
  - n_layer: 6, n_head: 6, n_embd: 384, dropout: 0.2
  - max_iters:  5000
  - lr: 1e-3, weight_decay: 0.1, beta1: 0.9, beta2: 0.99
  - warmup_iters: 100, cosine decay

运行方式：
  python run_fair_benchmark.py                  # 仅 baseline
  python run_fair_benchmark.py --also_new_opts  # baseline + 重跑新优化器（opt1-5）
  python run_fair_benchmark.py --only adam adamw lion  # 指定子集
"""

import os
import sys
import time
import subprocess
import argparse
from pathlib import Path

REPO_DIR = Path(__file__).parent.resolve()
CONFIG_DIR = REPO_DIR / "config"

# Optionally point to a dedicated nanoGPT Python via NANOGPT_PYTHON.
NANOGPT_PYTHON = os.environ.get("NANOGPT_PYTHON", "")
PYTHON = NANOGPT_PYTHON if NANOGPT_PYTHON and Path(NANOGPT_PYTHON).exists() else sys.executable

# ── 统一训练配置模板 ──────────────────────────────────────────────────────────
CONFIG_TEMPLATE = """\
# 公平基准测试配置: {name}
# 与新设计优化器 opt1-opt5 使用完全相同的超参数

out_dir = 'out-bench-{name}'
eval_interval = 250
eval_iters = 200
log_interval = 50

always_save_checkpoint = False

wandb_log = False
dataset = 'shakespeare_char'
gradient_accumulation_steps = 1
batch_size = 64
block_size = 256

n_layer = 6
n_head = 6
n_embd = 384
dropout = 0.2

optimizer_name = '{name}'
learning_rate = 1e-3
max_iters = 5000
lr_decay_iters = 5000
min_lr = 1e-4
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.99

warmup_iters = 100
track_memory = True
compile = True
"""

# 要测试的 baseline 优化器（内置在 optimizers/__init__.py 中）
BASELINES = ["adamw", "adam", "lion", "muon", "sophia", "sgd"]

# 新设计优化器（可选重跑，排除 opt4/opt6 离群点）
NEW_OPTS = ["opt1", "opt2", "opt3", "opt5"]


def write_config(name: str, out_dir_suffix: str = None) -> Path:
    """生成统一配置文件"""
    cfg_path = CONFIG_DIR / f"bench_{name}.py"
    content = CONFIG_TEMPLATE.format(name=name)
    if out_dir_suffix:
        content = content.replace(f"out-bench-{name}", f"out-bench-{out_dir_suffix}")
    with open(cfg_path, "w") as f:
        f.write(content)
    return cfg_path


def run_one(name: str, cfg_path: Path) -> dict:
    """运行单个优化器训练，返回结果摘要"""
    cmd = [PYTHON, "train.py", str(cfg_path), f"--optimizer_name={name}"]
    print(f"\n{'='*60}")
    print(f"[BENCH] 开始训练: {name}")
    print(f"[BENCH] 命令: {' '.join(cmd)}")
    print(f"{'='*60}")
    t0 = time.time()
    try:
        proc = subprocess.run(cmd, cwd=str(REPO_DIR), timeout=3600)
        status = "success" if proc.returncode == 0 else f"failed(rc={proc.returncode})"
    except subprocess.TimeoutExpired:
        status = "timeout"
    except Exception as e:
        status = f"error: {e}"
    elapsed = time.time() - t0
    return {"name": name, "status": status, "elapsed_s": round(elapsed, 1)}


def check_data():
    """确保 shakespeare_char 数据集存在"""
    data_dir = REPO_DIR / "data" / "shakespeare_char"
    if not (data_dir / "train.bin").exists():
        print("[BENCH] 准备 Shakespeare 数据集...")
        subprocess.run(
            [PYTHON, "data/shakespeare_char/prepare.py"],
            cwd=str(REPO_DIR), check=True,
        )
        print("[BENCH] 数据集准备完成")
    else:
        print("[BENCH] 数据集已存在，跳过")


def main():
    parser = argparse.ArgumentParser(description="公平基准测试")
    parser.add_argument(
        "--only", nargs="+", metavar="OPT",
        help="只跑指定的优化器（例如 --only adam adamw lion）"
    )
    parser.add_argument(
        "--also_new_opts", action="store_true",
        help="同时重跑新设计优化器 opt1/opt2/opt3/opt5"
    )
    parser.add_argument(
        "--skip_existing", action="store_true",
        help="跳过已有 results JSON 的优化器"
    )
    args = parser.parse_args()

    check_data()

    targets = args.only if args.only else BASELINES[:]
    if args.also_new_opts:
        targets += NEW_OPTS

    print(f"\n[BENCH] 待测优化器: {targets}")
    print(f"[BENCH] 配置: batch=64, block=256, max_iters=5000, lr=1e-3")
    print(f"[BENCH] 结果将保存到 out-bench-{{name}}/results_{{name}}.json\n")

    results = []
    for name in targets:
        out_dir = REPO_DIR / f"out-bench-{name}"

        if args.skip_existing:
            result_file = out_dir / f"results_{name}.json"
            if result_file.exists():
                print(f"[BENCH] 跳过 {name}（结果已存在）")
                continue

        cfg_path = write_config(name)
        result = run_one(name, cfg_path)
        results.append(result)

        # 打印状态
        print(f"\n[BENCH] {name}: {result['status']}  ({result['elapsed_s']:.0f}s)")

    print(f"\n{'='*60}")
    print("[BENCH] 全部训练完成！")
    for r in results:
        icon = "✓" if r["status"] == "success" else "✗"
        print(f"  {icon}  {r['name']:<12}  {r['status']}  {r['elapsed_s']:.0f}s")
    print(f"\n[BENCH] 结果目录: out-bench-*/results_*.json")
    print("[BENCH] 运行 python plot_fair_pareto.py 生成 Pareto 图")


if __name__ == "__main__":
    main()
