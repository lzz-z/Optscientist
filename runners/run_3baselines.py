"""
公平对比实验：Muon / AdamW / SGD+momentum
三者使用完全相同的 DSL 编译 → train_dsl.py 流程，分别跑在 GPU 0/1/2 上。

运行方式：
  cd autoresearch
  .venv/bin/python run_3baselines.py
"""

import os, sys, json, time, subprocess
from pathlib import Path

_WORK_DIR = Path(__file__).resolve().parent.parent
_WORKER   = _WORK_DIR / "runners" / "dsl_baseline_worker.py"

BASELINES = {
    "muon_dsl": {
        "gpu": 0,
        "desc": "Muon — polar+momentum (1 state)",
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
        "desc": "AdamW — m/sqrt(v) (2 states)",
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
    "sgd_momentum_dsl": {
        "gpu": 2,
        "desc": "SGD+momentum — pure momentum (1 state)",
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


def write_program_file(name, dsl, out_dir):
    content = f'# DSL Baseline: {name}\nDSL = """\n{dsl}"""\n'
    path = out_dir / f"_prog_{name}.py"
    path.write_text(content)
    return path


def main():
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_dir = _WORK_DIR / "experiments" / f"baselines_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)

    python = sys.executable

    print("=" * 70)
    print(f"  公平对比实验: Muon / AdamW / SGD+momentum")
    print(f"  输出目录: {out_dir}")
    print(f"  时间: {ts}")
    print("=" * 70)

    procs = {}
    prog_files = {}
    for name, spec in BASELINES.items():
        gpu = str(spec["gpu"])
        log = out_dir / f"{name}.log"
        prog_path = write_program_file(name, spec["dsl"], out_dir)
        prog_files[name] = prog_path
        print(f"  启动 [{name:<20}] GPU {gpu}  — {spec['desc']}")
        proc = subprocess.Popen(
            [python, str(_WORKER), gpu, name, str(prog_path), str(out_dir)],
            stdout=open(log, "w"),
            stderr=subprocess.STDOUT,
        )
        procs[name] = (proc, log, spec)

    print(f"\n  3 个实验已启动，等待完成 (~8-10 分钟)...\n")

    done = set()
    while len(done) < len(procs):
        time.sleep(15)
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
                          f"无结果文件 (exit={ret})")

    for p in prog_files.values():
        p.unlink(missing_ok=True)

    print("\n" + "=" * 70)
    print("  最终结果")
    print("=" * 70)
    print(f"  {'优化器':<22} {'val_bpb':>9} {'n_states':>9} {'steps':>7} {'mfu%':>7} {'tok/s':>12}")
    print("  " + "-" * 70)

    all_results = {}
    for name in BASELINES:
        rf = out_dir / f"{name}.json"
        m = json.loads(rf.read_text()) if rf.exists() else {}
        all_results[name] = m

    sorted_names = sorted(
        all_results.keys(),
        key=lambda n: all_results[n].get("val_bpb", 99.0),
    )
    for name in sorted_names:
        m = all_results[name]
        bpb = m.get("val_bpb", float("nan"))
        ns = int(m.get("n_states", 0))
        steps = int(m.get("num_steps", 0))
        mfu = m.get("mfu_percent", 0)
        tok_m = m.get("total_tokens_M", 0)
        train_s = m.get("training_seconds", 300)
        tok_per_s = int(tok_m * 1e6 / train_s) if train_s > 0 else 0
        print(f"  {name:<22} {bpb:>9.4f} {ns:>9} {steps:>7} {mfu:>7.2f}% {tok_per_s:>12,}")

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(all_results, indent=2))
    print(f"\n  结果已保存: {summary_path}")


if __name__ == "__main__":
    main()
