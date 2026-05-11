"""
在完全相同的训练脚本/超参/数据条件下，对比：
  - MUON_VARIANT=native（原生 Muon step）
  - MUON_VARIANT=dsl    （DSL 落地版：row_norm(polar(fisher_diag(v,eps)*m))）

两次 run 各 5 分钟预算，分别使用不同 GPU 并行执行，确保对比公平且省时间。

运行方式：
  cd autoresearch
  .venv/bin/python run_muon_variant_compare.py
"""

import os
import subprocess
import time
from pathlib import Path


WORK_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = WORK_DIR / "experiments" / f"muon_variant_compare_{time.strftime('%Y%m%d_%H%M%S')}"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def launch(name: str, gpu: int, muon_variant: str) -> subprocess.Popen:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["MUON_VARIANT"] = muon_variant
    env["PYTHONUNBUFFERED"] = "1"
    log_path = OUT_DIR / f"{name}.log"
    # 用同一个 venv 的 python，避免 uv 子进程的额外缓冲/延迟
    python = str(WORK_DIR / ".venv" / "bin" / "python")
    cmd = [python, "-u", str(WORK_DIR / "trainers" / "train.py")]
    return subprocess.Popen(
        cmd,
        cwd=str(WORK_DIR),
        env=env,
        stdout=open(log_path, "w"),
        stderr=subprocess.STDOUT,
    )


def main():
    print(f"输出目录: {OUT_DIR}")
    print("并行启动两次 5 分钟训练：")
    print("  - GPU0: MUON_VARIANT=native")
    print("  - GPU1: MUON_VARIANT=dsl")

    p_native = launch("native", gpu=0, muon_variant="native")
    p_dsl = launch("dsl", gpu=1, muon_variant="dsl")

    ret_native = p_native.wait()
    ret_dsl = p_dsl.wait()

    print("---")
    print(f"native exit: {ret_native}  log: {OUT_DIR/'native.log'}")
    print(f"dsl    exit: {ret_dsl}     log: {OUT_DIR/'dsl.log'}")
    print("---")
    print("你可以用下面命令快速查看每个 run 的最终指标：")
    print(f"  tail -n 30 {OUT_DIR/'native.log'}")
    print(f"  tail -n 30 {OUT_DIR/'dsl.log'}")


if __name__ == "__main__":
    main()
