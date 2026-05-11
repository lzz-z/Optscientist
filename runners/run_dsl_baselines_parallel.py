"""
并行在 6 张 GPU 上各跑一个 DSL baseline。
每个子进程独立持有一张 GPU，互不干扰。

运行方式：
  cd autoresearch
  uv run run_dsl_baselines_parallel.py
"""

import os, sys, json, time, tempfile, subprocess
from pathlib import Path

_WORK_DIR = Path(__file__).resolve().parent.parent
_OE_DIR   = _WORK_DIR / "openevolve_optimizer"
_WORKER   = _WORK_DIR / "runners" / "dsl_baseline_worker.py"

# ── 6 个 baseline DSL 定义 ────────────────────────────────────────────────
BASELINES = {
    "muon_dsl": {
        "gpu": 0,
        "desc": "Muon — polar+momentum",
        "dsl": (
            "meta kind = Mat2D\n"
            "hparam lr       = 0.02\n"
            "hparam momentum = 0.95\n"
            "\n"
            "state m = momentum * m + (1 - momentum) * grad\n"
            "update = polar(m)\n"
        ),
    },
    "adamw_dsl": {
        "gpu": 1,
        "desc": "AdamW — m/sqrt(v)",
        "dsl": (
            "meta kind = Mat2D\n"
            "hparam lr    = 3e-4\n"
            "hparam beta1 = 0.9\n"
            "hparam beta2 = 0.999\n"
            "hparam wd    = 0.1\n"
            "\n"
            "state m = beta1 * m + (1 - beta1) * grad\n"
            "state v = beta2 * v + (1 - beta2) * square(grad)\n"
            "update = m / (sqrt(v) + eps)\n"
        ),
    },
    "rmsprop_dsl": {
        "gpu": 2,
        "desc": "RMSProp — grad/sqrt(v)  (对应原 adagrad 基线)",
        "dsl": (
            "meta kind = Mat2D\n"
            "hparam lr    = 1e-3\n"
            "hparam beta2 = 0.999\n"
            "\n"
            "state v = beta2 * v + (1 - beta2) * square(grad)\n"
            "update = grad / (sqrt(v) + eps)\n"
        ),
    },
    "lion_dsl": {
        "gpu": 3,
        "desc": "Lion — sign(interpolated gradient)",
        "dsl": (
            "meta kind = Mat2D\n"
            "hparam lr    = 1e-4\n"
            "hparam beta1 = 0.9\n"
            "hparam beta2 = 0.99\n"
            "\n"
            "state m = beta2 * m + (1 - beta2) * grad\n"
            "update = sign(beta1 * m + (1 - beta1) * grad)\n"
        ),
    },
    "sophia_dsl": {
        "gpu": 4,
        "desc": "Sophia — m/clip(h,gamma)",
        "dsl": (
            "meta kind = Mat2D\n"
            "hparam lr    = 3e-4\n"
            "hparam beta1 = 0.9\n"
            "hparam beta2 = 0.99\n"
            "hparam gamma = 0.01\n"
            "\n"
            "state m = beta1 * m + (1 - beta1) * grad\n"
            "state h = beta2 * h + (1 - beta2) * square(grad)\n"
            "update = m / clip(h, gamma)\n"
        ),
    },
    "sgd_momentum_dsl": {
        "gpu": 5,
        "desc": "SGD+momentum — pure momentum",
        "dsl": (
            "meta kind = Mat2D\n"
            "hparam lr       = 0.02\n"
            "hparam momentum = 0.9\n"
            "\n"
            "state m = momentum * m + (1 - momentum) * grad\n"
            "update = m\n"
        ),
    },
}

# native PyTorch 对照值
NATIVE_BPB = {
    "muon_dsl":         1.0862,
    "adamw_dsl":        1.2572,
    "rmsprop_dsl":      1.3459,
    "lion_dsl":         1.4231,
    "sophia_dsl":       1.4706,
    "sgd_momentum_dsl": 1.6706,
}


def write_program_file(name: str, dsl: str, out_dir: Path) -> Path:
    """把 DSL 包装成 program.py 格式写到临时文件，供 evaluator 读取。"""
    content = f"# DSL Baseline: {name}\nDSL = \"\"\"\n{dsl}\"\"\"\n"
    path = out_dir / f"_prog_{name}.py"
    path.write_text(content)
    return path


def main():
    out_dir = _WORK_DIR / "experiments" / "dsl_baselines"
    out_dir.mkdir(parents=True, exist_ok=True)

    python = sys.executable

    print("=" * 70)
    print("  DSL Baseline Benchmark — 6 GPUs in parallel")
    print("=" * 70)

    procs = {}
    prog_files = {}
    for name, spec in BASELINES.items():
        gpu  = str(spec["gpu"])
        log  = out_dir / f"{name}.log"

        # 写 program 文件供 worker 调用
        prog_path = write_program_file(name, spec["dsl"], out_dir)
        prog_files[name] = prog_path

        print(f"  Launching [{name:<20}] GPU {gpu}  — {spec['desc']}")
        proc = subprocess.Popen(
            [python, str(_WORKER), gpu, name, str(prog_path), str(out_dir)],
            stdout=open(log, "w"),
            stderr=subprocess.STDOUT,
        )
        procs[name] = (proc, log, spec)

    print(f"\n  All 6 launched. Waiting (~8-10 min per run)...\n")

    done = set()
    while len(done) < len(procs):
        time.sleep(20)
        for name, (proc, log, spec) in procs.items():
            if name in done:
                continue
            ret = proc.poll()
            if ret is not None:
                done.add(name)
                result_file = out_dir / f"{name}.json"
                if result_file.exists():
                    m = json.loads(result_file.read_text())
                    if "val_bpb" in m:
                        print(f"  ✓ [{name:<20}] GPU{spec['gpu']}  "
                              f"val_bpb={m['val_bpb']:.4f}  "
                              f"n_states={int(m.get('n_states', 0))}  "
                              f"steps={int(m.get('num_steps', 0))}  "
                              f"mfu={m.get('mfu_percent', 0):.2f}%  "
                              f"wall={m.get('wall_seconds', 0)}s")
                    else:
                        print(f"  ✗ [{name:<20}] GPU{spec['gpu']}  "
                              f"FAILED: {m.get('error', 'unknown')[:80]}")
                else:
                    print(f"  ✗ [{name:<20}] GPU{spec['gpu']}  "
                          f"no result file (exit={ret})")

    # 清理临时 program 文件
    for p in prog_files.values():
        p.unlink(missing_ok=True)

    # ── 汇总 ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  FINAL SUMMARY — DSL Framework vs Native PyTorch")
    print("=" * 70)
    print(f"  {'Optimizer':<22} {'DSL bpb':>9} {'Native bpb':>11} "
          f"{'Δ(DSL-Native)':>14} {'n_st':>5} {'steps':>6} {'mfu%':>6}")
    print("  " + "-" * 75)

    all_results = {}
    for name in BASELINES:
        rf = out_dir / f"{name}.json"
        m  = json.loads(rf.read_text()) if rf.exists() else {}
        all_results[name] = m

    sorted_names = sorted(
        all_results.keys(),
        key=lambda n: all_results[n].get("val_bpb", 99.0),
    )
    for name in sorted_names:
        m   = all_results[name]
        bpb = m.get("val_bpb", float("nan"))
        nat = NATIVE_BPB.get(name, float("nan"))
        delta = bpb - nat if (bpb == bpb and nat == nat) else float("nan")
        print(f"  {name:<22} {bpb:>9.4f} {nat:>11.4f} "
              f"{delta:>+14.4f} "
              f"{int(m.get('n_states', 0)):>5} "
              f"{int(m.get('num_steps', 0)):>6} "
              f"{m.get('mfu_percent', 0):>6.2f}%")

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(all_results, indent=2))
    print(f"\n  Saved: {summary_path}")


if __name__ == "__main__":
    main()
