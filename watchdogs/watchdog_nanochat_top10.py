"""
Sequential watchdog for running the top-10 multiscale DSL optimizers with nanochat d21.

Behavior:
- Discover `rank_001__.../optimizer.dsl` ... `rank_010__.../optimizer.dsl`
- Run them in order with `train_nanochat_d21_dsl.py`
- Store per-run logs and a watchdog state json
- Retry failed runs a limited number of times
- Skip runs that already have a valid `result.json`
- After the full queue finishes, launch `python gpu_run.py 0,1,2,3` in background
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

AUTORESEARCH_DIR = Path(__file__).resolve().parents[1]
if str(AUTORESEARCH_DIR) not in sys.path:
    sys.path.insert(0, str(AUTORESEARCH_DIR))

from runtime.repo_paths import DEFAULT_PYTHON_BIN, GPU_RUN_PATH

DEFAULT_SOURCE_DIR = AUTORESEARCH_DIR / "pareto_opt" / "multiscale_top10_20260403"
DEFAULT_TRAINER = AUTORESEARCH_DIR / "trainers" / "train_nanochat_d21_dsl.py"
DEFAULT_PYTHON = DEFAULT_PYTHON_BIN


def ts() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg: str, level: str = "INFO") -> str:
    line = f"[{ts()}] [{level:5s}] {msg}"
    print(line, flush=True)
    return line


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Watchdog for sequential nanochat top10 DSL runs")
    parser.add_argument("--source-dir", default=str(DEFAULT_SOURCE_DIR))
    parser.add_argument("--trainer-script", default=str(DEFAULT_TRAINER))
    parser.add_argument("--python-bin", default=str(DEFAULT_PYTHON))
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--keepalive-gpus", default="")
    parser.add_argument("--output-root", default="")
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--retry-delay", type=int, default=60)
    parser.add_argument("--poll-interval", type=int, default=30)
    parser.add_argument("--start-rank", type=int, default=1)
    parser.add_argument("--end-rank", type=int, default=10)
    parser.add_argument("--extra-trainer-args", default="", help="Extra args appended to trainer command")
    parser.add_argument("--skip-keepalive", action="store_true")
    return parser.parse_args()


def open_log(log_dir: Path, name: str):
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = log_dir / f"{stamp}_{name}.log"
    fh = open(path, "w", buffering=1)
    return fh, path


def load_runs(source_dir: Path, start_rank: int, end_rank: int) -> list[dict]:
    runs = []
    for rank in range(start_rank, end_rank + 1):
        prefix = f"rank_{rank:03d}__"
        matches = sorted(p for p in source_dir.iterdir() if p.is_dir() and p.name.startswith(prefix))
        if not matches:
            raise FileNotFoundError(f"Cannot find optimizer directory for {prefix} in {source_dir}")
        run_dir = matches[0]
        dsl_path = run_dir / "optimizer.dsl"
        if not dsl_path.exists():
            raise FileNotFoundError(f"Missing {dsl_path}")
        runs.append(
            {
                "rank": rank,
                "name": run_dir.name,
                "source_dir": str(run_dir),
                "dsl_path": str(dsl_path),
            }
        )
    return runs


def is_completed(output_dir: Path) -> bool:
    result_path = output_dir / "result.json"
    if not result_path.exists():
        return False
    try:
        data = json.loads(result_path.read_text())
    except Exception:
        return False
    return "val_bpb" in data


def write_state(state_path: Path, state: dict) -> None:
    state_path.write_text(json.dumps(state, indent=2, ensure_ascii=False))


def kill_proc(proc: subprocess.Popen | None, name: str, timeout: int = 20) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGTERM)
        log(f"SIGTERM -> {name} (pid={proc.pid}, pgid={pgid})", "WARN")
    except Exception:
        pass
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            log(f"SIGKILL -> {name}", "WARN")
        except Exception:
            pass


def launch_keepalive(python_bin: str, gpus: str, log_path: Path) -> None:
    if not GPU_RUN_PATH.exists():
        log(f"gpu_run.py not found at {GPU_RUN_PATH}, skipping keepalive", "WARN")
        return
    with open(log_path, "ab") as f:
        subprocess.Popen(
            [python_bin, str(GPU_RUN_PATH), gpus],
            stdout=f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    log(f"Keepalive launched: {python_bin} {GPU_RUN_PATH} {gpus}")


def main() -> None:
    args = parse_args()
    source_dir = Path(args.source_dir)
    trainer_script = Path(args.trainer_script)
    python_bin = str(Path(args.python_bin))
    keepalive_gpus = args.keepalive_gpus or args.gpus

    if not source_dir.exists():
        raise FileNotFoundError(source_dir)
    if not trainer_script.exists():
        raise FileNotFoundError(trainer_script)
    if not Path(python_bin).exists():
        raise FileNotFoundError(python_bin)

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_root = Path(args.output_root) if args.output_root else (AUTORESEARCH_DIR / "nanochat_top10_runs" / f"watchdog_{stamp}")
    output_root.mkdir(parents=True, exist_ok=True)
    log_dir = output_root / "logs"
    state_path = output_root / "watchdog_state.json"
    keepalive_log = output_root / "gpu_keepalive.log"
    watchdog_log, watchdog_log_path = open_log(log_dir, "watchdog_nanochat_top10")

    def wlog(msg: str, level: str = "INFO") -> None:
        line = log(msg, level)
        watchdog_log.write(line + "\n")
        watchdog_log.flush()

    runs = load_runs(source_dir, args.start_rank, args.end_rank)
    state = {
        "source_dir": str(source_dir),
        "trainer_script": str(trainer_script),
        "python_bin": python_bin,
        "gpus": args.gpus,
        "output_root": str(output_root),
        "created_at": ts(),
        "watchdog_log": str(watchdog_log_path),
        "runs": runs,
        "completed": [],
        "failed": [],
        "current": None,
    }
    write_state(state_path, state)

    wlog("=" * 68)
    wlog("nanochat top10 watchdog 启动")
    wlog(f"  source_dir   : {source_dir}")
    wlog(f"  output_root  : {output_root}")
    wlog(f"  trainer      : {trainer_script}")
    wlog(f"  python       : {python_bin}")
    wlog(f"  gpus         : {args.gpus}")
    wlog(f"  watchdog_log : {watchdog_log_path}")
    wlog("=" * 68)

    current_proc: subprocess.Popen | None = None
    _shutdown = [False]

    def shutdown(signum, frame):
        wlog("收到终止信号，准备停止当前训练...", "WARN")
        _shutdown[0] = True
        kill_proc(current_proc, "trainer")
        if not args.skip_keepalive:
            launch_keepalive(python_bin, keepalive_gpus, keepalive_log)
        watchdog_log.close()
        raise SystemExit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    for item in runs:
        if _shutdown[0]:
            break
        rank = item["rank"]
        name = item["name"]
        dsl_path = Path(item["dsl_path"])
        run_output_dir = output_root / name

        if is_completed(run_output_dir):
            wlog(f"[rank {rank:03d}] 已完成，跳过: {name}")
            state["completed"].append({"rank": rank, "name": name, "output_dir": str(run_output_dir), "skipped_existing": True})
            state["current"] = None
            write_state(state_path, state)
            continue

        attempt = 0
        success = False
        while attempt <= args.max_retries and not _shutdown[0]:
            attempt += 1
            run_log, run_log_path = open_log(log_dir, f"{name}__attempt{attempt}")
            cmd = [
                python_bin,
                str(trainer_script),
                "--dsl-path", str(dsl_path),
                "--output-dir", str(run_output_dir),
                "--gpus", args.gpus,
                "--resource-env", "autoresearch",
                "--skip-keepalive",
            ]
            if args.extra_trainer_args.strip():
                cmd.extend(args.extra_trainer_args.strip().split())

            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = args.gpus

            state["current"] = {
                "rank": rank,
                "name": name,
                "attempt": attempt,
                "dsl_path": str(dsl_path),
                "output_dir": str(run_output_dir),
                "log_path": str(run_log_path),
                "cmd": cmd,
                "started_at": ts(),
            }
            write_state(state_path, state)
            wlog(f"[rank {rank:03d}] 启动 attempt {attempt}: {name}")
            wlog(f"  log -> {run_log_path}")
            current_proc = subprocess.Popen(
                cmd,
                stdout=run_log,
                stderr=subprocess.STDOUT,
                env=env,
                cwd=str(AUTORESEARCH_DIR),
                preexec_fn=os.setsid,
            )

            while current_proc.poll() is None and not _shutdown[0]:
                time.sleep(args.poll_interval)
                wlog(f"[rank {rank:03d}] 运行中: {name} (attempt {attempt}, pid={current_proc.pid})")

            run_log.close()
            if _shutdown[0]:
                kill_proc(current_proc, "trainer")
                break

            exit_code = current_proc.returncode
            if exit_code == 0 and is_completed(run_output_dir):
                wlog(f"[rank {rank:03d}] 完成: {name}")
                state["completed"].append(
                    {
                        "rank": rank,
                        "name": name,
                        "output_dir": str(run_output_dir),
                        "attempts": attempt,
                        "log_path": str(run_log_path),
                    }
                )
                state["current"] = None
                write_state(state_path, state)
                success = True
                current_proc = None
                break

            wlog(f"[rank {rank:03d}] 失败: {name} exit={exit_code} attempt={attempt}", "WARN")
            if attempt > args.max_retries:
                state["failed"].append(
                    {
                        "rank": rank,
                        "name": name,
                        "output_dir": str(run_output_dir),
                        "attempts": attempt,
                        "log_path": str(run_log_path),
                        "exit_code": exit_code,
                    }
                )
                state["current"] = None
                write_state(state_path, state)
                current_proc = None
                break

            wlog(f"[rank {rank:03d}] {args.retry_delay}s 后重试...", "WARN")
            time.sleep(args.retry_delay)
            current_proc = None

        if not success and not _shutdown[0]:
            wlog(f"[rank {rank:03d}] 最终失败，继续下一个优化器", "WARN")

    state["finished_at"] = ts()
    state["current"] = None
    write_state(state_path, state)

    if not _shutdown[0] and not args.skip_keepalive:
        launch_keepalive(python_bin, keepalive_gpus, keepalive_log)

    wlog("watchdog 结束")
    watchdog_log.close()


if __name__ == "__main__":
    main()
