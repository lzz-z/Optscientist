"""
Top 8 DSL 优化器 vs 原生 Muon 公平对比。
在完全相同的 train.py 框架下（同模型/数据/超参/schedule/5分钟预算），
通过 MUON_VARIANT 环境变量选择不同的 matrix 更新规则。

8 张 GPU 并行，每张跑一个变体。

运行方式：
  cd autoresearch
  .venv/bin/python run_top8_native_compare.py
"""

import os
import json
import subprocess
import time
import re
from pathlib import Path

WORK_DIR = Path(__file__).resolve().parent.parent
TS = time.strftime("%Y%m%d_%H%M%S")
OUT_DIR = WORK_DIR / "experiments" / f"top8_vs_native_{TS}"
OUT_DIR.mkdir(parents=True, exist_ok=True)

VARIANTS = [
    # (name,                      gpu, MUON_VARIANT env value,       description)
    ("native_muon",               0,   "native",                     "原生 Muon (Nesterov+polar+NorMuon+cautious wd)"),
    ("rownorm_polar_fd_m",        1,   "rownorm_polar_fd_m",         "DSL#1: row_norm(polar(fd*m)) [2-state]"),
    ("colnorm_polar_fd_m",        2,   "colnorm_polar_fd_m",         "DSL#3: col_norm(polar(fd*m)) [2-state]"),
    ("polar_m",                   3,   "polar_m",                    "DSL#4: polar(m) [1-state]"),
    ("colnorm_polar_m",           4,   "colnorm_polar_m",            "DSL#5: col_norm(polar(m)) [1-state]"),
    ("polar_fd_m",                5,   "polar_fd_m",                 "DSL#6: polar(fd*m) [2-state]"),
    ("polar_fd_rownorm_m",        6,   "polar_fd_rownorm_m",         "DSL#7: polar(fd*row_norm(m)) [2-state]"),
    ("polar_fd_m_div_sqrtv",      7,   "polar_fd_m_div_sqrtv",       "DSL#8: polar(fd*m)/(sqrt(v)+eps) [2-state]"),
]


def launch(name, gpu, variant):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["MUON_VARIANT"] = variant
    env["PYTHONUNBUFFERED"] = "1"
    log_path = OUT_DIR / f"{name}.log"
    python = str(WORK_DIR / ".venv" / "bin" / "python")
    cmd = [python, "-u", str(WORK_DIR / "trainers" / "train.py")]
    return subprocess.Popen(cmd, cwd=str(WORK_DIR), env=env,
                            stdout=open(log_path, "w"), stderr=subprocess.STDOUT)


def parse_results(log_path):
    try:
        text = log_path.read_text()
    except Exception:
        return {}
    metrics = {}
    in_results = False
    for line in text.splitlines():
        if line.strip() == "---":
            in_results = True
            continue
        if in_results:
            m = re.match(r"^(\w+):\s+(.+)$", line.strip())
            if m:
                try:
                    metrics[m.group(1)] = float(m.group(2))
                except ValueError:
                    metrics[m.group(1)] = m.group(2).strip()
    return metrics


def main():
    print("=" * 80)
    print(f"  Top 8 DSL 优化器 vs 原生 Muon 公平对比")
    print(f"  输出目录: {OUT_DIR}")
    print(f"  时间: {TS}")
    print("=" * 80)

    procs = {}
    for name, gpu, variant, desc in VARIANTS:
        print(f"  GPU{gpu}: {name:<28} — {desc}")
        procs[name] = (launch(name, gpu, variant), gpu, desc)

    print(f"\n  {len(VARIANTS)} 个实验已启动，等待完成 (~7-10 分钟)...\n")

    done = set()
    while len(done) < len(procs):
        time.sleep(15)
        for name, (proc, gpu, desc) in procs.items():
            if name in done:
                continue
            ret = proc.poll()
            if ret is not None:
                done.add(name)
                log_path = OUT_DIR / f"{name}.log"
                m = parse_results(log_path)
                bpb = m.get("val_bpb", "N/A")
                status = "✓" if ret == 0 and isinstance(bpb, float) else "✗"
                bpb_str = f"{bpb:.6f}" if isinstance(bpb, float) else str(bpb)
                print(f"  {status} GPU{gpu} [{name:<28}] val_bpb={bpb_str}  exit={ret}")

    print("\n" + "=" * 80)
    print("  最终结果（按 val_bpb 排序）")
    print("=" * 80)
    print(f"  {'排名':<4} {'变体名':<28} {'val_bpb':>10} {'states':>7} {'steps':>7} {'mfu%':>7} {'peak_MB':>10}")
    print("  " + "-" * 78)

    all_results = {}
    for name, gpu, variant, desc in VARIANTS:
        log_path = OUT_DIR / f"{name}.log"
        m = parse_results(log_path)
        n_states = "2" if "fd" in variant else ("1" if variant != "native" else "1+s")
        m["n_states"] = n_states
        m["desc"] = desc
        all_results[name] = m

    sorted_names = sorted(all_results, key=lambda n: all_results[n].get("val_bpb", 99.0))
    for rank, name in enumerate(sorted_names, 1):
        m = all_results[name]
        bpb = m.get("val_bpb", float("nan"))
        steps = int(m.get("num_steps", 0))
        mfu = m.get("mfu_percent", 0)
        peak = m.get("peak_vram_mb", 0)
        ns = m.get("n_states", "?")
        bpb_s = f"{bpb:.6f}" if isinstance(bpb, float) else str(bpb)
        print(f"  {rank:<4} {name:<28} {bpb_s:>10} {ns:>7} {steps:>7} {mfu:>7.2f}% {peak:>10.1f}")

    summary_path = OUT_DIR / "summary.json"
    summary_path.write_text(json.dumps(all_results, indent=2))
    print(f"\n  结果已保存: {summary_path}")


if __name__ == "__main__":
    main()
