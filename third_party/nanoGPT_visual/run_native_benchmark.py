"""
"原生超参"基准测试：每个优化器使用其匹配的最佳超参数
固定部分（完全相同）: dataset, batch_size, block_size, 模型架构, max_iters

运行方式:
  conda run -n nanogpt python run_native_benchmark.py
  conda run -n nanogpt python run_native_benchmark.py --only adamw muon sgd
  conda run -n nanogpt python run_native_benchmark.py --skip_existing
"""

import os, sys, time, subprocess, argparse
from pathlib import Path

REPO_DIR = Path(__file__).parent.resolve()
CONFIG_DIR = REPO_DIR / "config"
NANOGPT_PYTHON = os.environ.get("NANOGPT_PYTHON", "")
PYTHON = NANOGPT_PYTHON if NANOGPT_PYTHON and Path(NANOGPT_PYTHON).exists() else sys.executable

# ── 固定实验设置（数据 / 模型 / 训练规模） ──────────────────────────────────
FIXED = dict(
    dataset                  = "shakespeare_char",
    batch_size               = 64,
    block_size               = 256,
    n_layer                  = 6,
    n_head                   = 6,
    n_embd                   = 384,
    dropout                  = 0.2,
    max_iters                = 5000,
    lr_decay_iters           = 5000,
    eval_interval            = 250,
    eval_iters               = 200,
    log_interval             = 50,
    warmup_iters             = 100,
    always_save_checkpoint   = False,
    wandb_log                = False,
    track_memory             = True,
    compile                  = True,
    gradient_accumulation_steps = 1,
)

# ── 每个优化器各自的超参数（只设置与 train.py 默认值不同的项） ──────────────
# 参考来源: speedrun_*.py + 优化器作者推荐值
OPT_HPARAMS = {
    # ── Baselines ────────────────────────────────────────────────────────
    "adamw": dict(
        learning_rate = 1e-3,
        min_lr        = 1e-4,
        beta1         = 0.9,
        beta2         = 0.95,
        weight_decay  = 0.1,
    ),
    "adam": dict(
        learning_rate = 1e-3,
        min_lr        = 1e-4,
        beta1         = 0.9,
        beta2         = 0.95,
        weight_decay  = 0.0,   # vanilla Adam: 无 decoupled weight decay
    ),
    "lion": dict(
        learning_rate = 1e-4,  # Lion 需比 AdamW 小 ~10x
        min_lr        = 1e-5,
        beta1         = 0.9,
        beta2         = 0.99,
        weight_decay  = 1.0,   # Lion 需比 AdamW 大 ~10x
    ),
    "muon": dict(
        learning_rate = 0.02,  # 正交化后 update 幅度约 1/lr，需大 lr
        min_lr        = 2e-3,
        momentum      = 0.95,
        weight_decay  = 0.0,
    ),
    "sophia": dict(
        learning_rate = 1e-3,
        min_lr        = 1e-4,
        beta1         = 0.965,
        beta2         = 0.99,
        weight_decay  = 0.1,
        rho           = 3e-4,  # 匹配 clip_norm=1.0 下的梯度幅度
    ),
    "sgd": dict(
        learning_rate = 1e-2,  # SGD 需比 Adam 大约 10x
        min_lr        = 1e-3,
        momentum      = 0.9,
        weight_decay  = 1e-4,
    ),
    # ── DSL 新设计优化器 ───────────────────────────────────────────────────
    # opt1/opt3/opt5 实测在 lr=1e-3, beta2=0.99 下收敛最优
    "opt1": dict(
        learning_rate = 1e-3,
        min_lr        = 1e-4,
        beta1         = 0.9,
        beta2         = 0.99,
        weight_decay  = 0.1,
    ),
    "opt2": dict(   # ShampooAdaptive: 使用内置默认 lr=3e-4, beta2=0.999
        learning_rate = 3e-4,
        min_lr        = 3e-5,
        beta1         = 0.9,
        beta2         = 0.999,
        weight_decay  = 0.0,
    ),
    "opt3": dict(
        learning_rate = 1e-3,
        min_lr        = 1e-4,
        beta1         = 0.9,
        beta2         = 0.99,
        weight_decay  = 0.1,
    ),
    "opt5": dict(
        learning_rate = 1e-3,
        min_lr        = 1e-4,
        beta1         = 0.9,
        beta2         = 0.99,
        weight_decay  = 0.1,
    ),
}

ALL_OPTS = list(OPT_HPARAMS.keys())


def make_config(name: str) -> Path:
    """生成每个优化器独立的训练配置文件"""
    params = {**FIXED, **OPT_HPARAMS[name]}
    params["out_dir"]         = f"'out-native-{name}'"
    params["optimizer_name"]  = f"'{name}'"

    lines = [f"# 原生超参配置: {name}", ""]
    for k, v in params.items():
        if isinstance(v, str):
            # 已经含引号的（如 "'out-native-adamw'"）直接写；否则补引号
            if v.startswith("'") or v.startswith('"'):
                lines.append(f"{k} = {v}")
            else:
                lines.append(f"{k} = '{v}'")
        elif isinstance(v, bool):
            lines.append(f"{k} = {str(v)}")
        else:
            lines.append(f"{k} = {v!r}")

    cfg_path = CONFIG_DIR / f"native_{name}.py"
    cfg_path.write_text("\n".join(lines) + "\n")
    return cfg_path


def run_one(name: str, cfg_path: Path) -> dict:
    cmd = [PYTHON, "train.py", str(cfg_path), f"--optimizer_name={name}"]
    print(f"\n{'='*62}")
    hp = OPT_HPARAMS[name]
    hp_str = "  ".join(f"{k}={v}" for k, v in hp.items())
    print(f"[NATIVE] {name:<8}  {hp_str}")
    print(f"[CMD]    {' '.join(cmd)}")
    t0 = time.time()
    try:
        proc = subprocess.run(cmd, cwd=str(REPO_DIR), timeout=7200)
        status = "success" if proc.returncode == 0 else f"failed(rc={proc.returncode})"
    except subprocess.TimeoutExpired:
        status = "timeout"
    except Exception as e:
        status = f"error: {e}"
    elapsed = time.time() - t0
    return {"name": name, "status": status, "elapsed_s": round(elapsed, 1)}


def check_data():
    data_dir = REPO_DIR / "data" / "shakespeare_char"
    if not (data_dir / "train.bin").exists():
        subprocess.run([PYTHON, "data/shakespeare_char/prepare.py"],
                       cwd=str(REPO_DIR), check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="+", metavar="OPT")
    parser.add_argument("--skip_existing", action="store_true")
    args = parser.parse_args()

    check_data()
    targets = args.only if args.only else ALL_OPTS

    print(f"\n[NATIVE] 待测优化器: {targets}")
    print(f"[NATIVE] 固定设置: batch={FIXED['batch_size']}, block={FIXED['block_size']}, "
          f"max_iters={FIXED['max_iters']}")
    print(f"[NATIVE] 每个优化器使用自己匹配的最佳超参数\n")

    results = []
    for name in targets:
        out_dir = REPO_DIR / f"out-native-{name}"
        if args.skip_existing and (out_dir / f"results_{name}.json").exists():
            print(f"[NATIVE] 跳过 {name}（已存在结果）")
            continue
        cfg = make_config(name)
        r   = run_one(name, cfg)
        results.append(r)
        print(f"[NATIVE] {name}: {r['status']}  ({r['elapsed_s']:.0f}s)")

    print(f"\n{'='*62}")
    print("[NATIVE] 全部完成！")
    for r in results:
        icon = "✓" if r["status"] == "success" else "✗"
        print(f"  {icon}  {r['name']:<10}  {r['status']}  {r['elapsed_s']:.0f}s")
    print("\n运行 python plot_native_pareto.py 生成图表")


if __name__ == "__main__":
    main()
