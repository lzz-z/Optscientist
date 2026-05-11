"""
watchdog_openevolve_api.py — 通过远程 OpenAI-compatible API 驱动 OpenEvolve
===========================================================================

和 `watchdog_openevolve.py` 不同，这个脚本:
  1. 不启动或监控本地 vLLM
  2. 直接把远程 API 参数注入 OpenEvolve 的 llm 配置
  3. 支持 checkpoint 续跑
  4. 支持可选多轮归档，把上一轮 best DSL 写回 initial_program.py

典型用法：
  1. 先在 autoresearch/.env 中填写：
       AUTORESEARCH_API_BASE=https://api.openai.com/v1
       AUTORESEARCH_API_KEY=...
       AUTORESEARCH_API_MODEL=gpt-4.1
  2. 再运行：
       cd autoresearch
       uv run watchdog_openevolve_api.py
"""

from __future__ import annotations

import argparse
import asyncio
import datetime
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

WORK_DIR = Path(__file__).resolve().parents[1]
if str(WORK_DIR) not in sys.path:
    sys.path.insert(0, str(WORK_DIR))

from runtime.repo_paths import (
    DEFAULT_SERVED_MODEL_NAME,
    DSL_COMPILER_DIR,
    OPENEVOLVE_DIR,
    ensure_sys_path,
)
from runtime.env_file import load_env_file

OE_DIR = WORK_DIR / "openevolve_optimizer"
LOG_DIR = WORK_DIR / "experiments" / "watchdog_logs"
ENV_FILE_PATH = WORK_DIR / ".env"
KEEPALIVE_GPU_RUN_PATH = (WORK_DIR.parent / "gpu_run.py").resolve()
KEEPALIVE_FALLBACK_GPU_RUN_PATH = (WORK_DIR / "gpu_run.py").resolve()

DEFAULT_TRAIN_GPUS = "0,1,2,3"
DEFAULT_OUTPUT_DIR = "openevolve_results_api"
DEFAULT_CONFIG_PATH = str(OE_DIR / "config.yaml")
DEFAULT_API_BASE = ""
DEFAULT_API_KEY = ""
DEFAULT_API_MODEL = ""
DEFAULT_KEEPALIVE_CONDA_ENV = "nanogpt"
DEFAULT_KEEPALIVE_GPUS = DEFAULT_TRAIN_GPUS

RESTART_BASE_DELAY = 15
RESTART_MAX_DELAY = 180
MONITOR_INTERVAL = 10


def ts() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg: str, level: str = "INFO") -> str:
    line = f"[{ts()}] [{level:5s}] {msg}"
    print(line, flush=True)
    return line


def open_log(name: str):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = LOG_DIR / f"{stamp}_{name}.log"
    fh = open(path, "w", buffering=1)
    return fh, str(path)


def resolve_runtime_settings(args: argparse.Namespace) -> dict[str, str | bool]:
    env_values = load_env_file(ENV_FILE_PATH)
    api_base = args.api_base or env_values.get("AUTORESEARCH_API_BASE") or os.environ.get("AUTORESEARCH_API_BASE", "")
    api_key = (
        args.api_key
        or env_values.get("AUTORESEARCH_API_KEY")
        or os.environ.get("AUTORESEARCH_API_KEY")
        or os.environ.get("OPENAI_API_KEY", "")
    )
    model = (
        args.model
        or env_values.get("AUTORESEARCH_API_MODEL")
        or os.environ.get("AUTORESEARCH_API_MODEL")
        or os.environ.get("AUTORESEARCH_SERVED_MODEL_NAME")
        or DEFAULT_SERVED_MODEL_NAME
    )
    return {
        "api_base": api_base,
        "api_key": api_key,
        "model": model,
        "env_path": str(ENV_FILE_PATH),
        "env_exists": ENV_FILE_PATH.exists(),
    }


def resolve_keepalive_script() -> Path:
    if KEEPALIVE_GPU_RUN_PATH.exists():
        return KEEPALIVE_GPU_RUN_PATH
    return KEEPALIVE_FALLBACK_GPU_RUN_PATH


def resolve_conda_hook() -> Path | None:
    conda_exe = os.environ.get("CONDA_EXE") or shutil.which("conda")
    if not conda_exe:
        return None

    try:
        proc = subprocess.run(
            [conda_exe, "info", "--base"],
            check=True,
            capture_output=True,
            text=True,
        )
        conda_base = Path(proc.stdout.strip())
    except Exception:
        conda_base = Path(conda_exe).resolve().parents[1]

    hook = conda_base / "etc" / "profile.d" / "conda.sh"
    return hook if hook.exists() else None


def launch_keepalive(args: argparse.Namespace, wlog_fn) -> bool:
    if args.skip_keepalive:
        wlog_fn("按参数跳过 GPU keepalive。", "WARN")
        return False

    keepalive_script = resolve_keepalive_script()
    if not keepalive_script.exists():
        wlog_fn(f"未找到 GPU keepalive 脚本: {keepalive_script}", "WARN")
        return False

    conda_hook = resolve_conda_hook()
    cmd_parts = []
    if conda_hook:
        cmd_parts.append(f"source {shlex.quote(str(conda_hook))}")
    else:
        cmd_parts.append("source ~/.bashrc >/dev/null 2>&1 || true")
    cmd_parts.append(f"conda activate {shlex.quote(args.keepalive_conda_env)}")
    cmd_parts.append(
        f"python {shlex.quote(str(keepalive_script))} {shlex.quote(args.keepalive_gpus)}"
    )
    shell_cmd = "; ".join(cmd_parts)

    keepalive_log, keepalive_log_path = open_log("gpu_keepalive")
    try:
        proc = subprocess.Popen(
            ["bash", "-lc", shell_cmd],
            stdout=keepalive_log,
            stderr=subprocess.STDOUT,
            cwd=str(keepalive_script.parent),
            preexec_fn=os.setsid,
        )
    finally:
        keepalive_log.close()

    wlog_fn(
        f"已启动 GPU keepalive (pid={proc.pid}) -> {keepalive_log_path}"
    )
    wlog_fn(
        f"keepalive 命令: conda activate {args.keepalive_conda_env}; "
        f"python {keepalive_script} {args.keepalive_gpus}"
    )
    return True


def kill_proc(proc: subprocess.Popen | None, name: str, timeout: int = 15) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGTERM)
        log(f"  SIGTERM -> {name} (pid={proc.pid}, pgid={pgid})")
    except (ProcessLookupError, PermissionError):
        pass
    try:
        proc.wait(timeout=timeout)
        log(f"  {name} 已停止")
    except subprocess.TimeoutExpired:
        log(f"  {name} 未响应，发送 SIGKILL", "WARN")
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass


def backoff(n_failures: int) -> float:
    return min(RESTART_BASE_DELAY * (2 ** max(0, n_failures - 1)), RESTART_MAX_DELAY)


def resolve_oe_path(raw_path: str) -> Path:
    path = Path(raw_path)
    if not path.is_absolute():
        path = OE_DIR / path
    return path.resolve()


def latest_checkpoint_path(output_dir: Path) -> str | None:
    ckpt_dir = output_dir / "checkpoints"
    if not ckpt_dir.exists():
        return None
    try:
        ckpts = [d for d in ckpt_dir.iterdir() if d.is_dir() and d.name.startswith("checkpoint_")]
        ckpts.sort(key=lambda p: int(p.name.split("_")[1]))
    except Exception:
        return None
    return str(ckpts[-1]) if ckpts else None


def extract_dsl_from_program(program_text: str) -> str | None:
    for quote in ['"""', "'''"]:
        pattern = rf"^DSL\s*=\s*{re.escape(quote)}(.*?){re.escape(quote)}"
        match = re.search(pattern, program_text, re.DOTALL | re.MULTILINE)
        if match:
            return match.group(1).strip()
    return None


def archive_and_reset(round_num: int, output_dir: Path, initial_program: Path, wlog_fn=None) -> None:
    def wlog(msg: str, level: str = "INFO") -> None:
        if wlog_fn:
            wlog_fn(msg, level)
        else:
            log(msg, level)

    best_py = output_dir / "best" / "best_program.py"
    best_info = output_dir / "best" / "best_program_info.json"

    best_metrics: dict = {}
    best_code = ""
    if best_info.exists():
        try:
            best_metrics = json.loads(best_info.read_text()).get("metrics", {})
        except Exception as exc:
            wlog(f"读取 best_program_info.json 失败: {exc}", "WARN")
    if best_py.exists():
        try:
            best_code = best_py.read_text()
        except Exception as exc:
            wlog(f"读取 best_program.py 失败: {exc}", "WARN")

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    archive_dir = output_dir.parent / f"{output_dir.name}_round{round_num:02d}_{stamp}"
    if output_dir.exists():
        shutil.move(str(output_dir), str(archive_dir))
        wlog(f"已归档到 {archive_dir}")

    if not best_code:
        wlog("未找到 best_program.py，initial_program.py 保持不变", "WARN")
        return

    dsl_text = extract_dsl_from_program(best_code)
    if not dsl_text:
        wlog("未能从 best_program.py 提取 DSL，initial_program.py 保持不变", "WARN")
        return

    val_bpb = best_metrics.get("val_bpb", "unknown")
    n_states = int(best_metrics.get("n_states", 0))
    new_content = f'''\
# ===========================================================================
# DSL Optimizer Program — evolved by OpenEvolve
# ===========================================================================
# RULES FOR THE LLM:
#   1. Only modify the DSL text inside the triple-quoted DSL string.
#   2. Keep the triple-quoted DSL string wrapper exactly as-is.
#   3. Do NOT add Python code outside the string.
#   4. The DSL will be compiled -> PyTorch optimizer and evaluated in fixed-step
#      multiscale stages.
# ===========================================================================
# Starting point for round {round_num + 1} (best from round {round_num}):
#   val_bpb = {val_bpb}  ({n_states} optimizer state(s))
#   Goal: improve cross-scale robustness and Pareto efficiency.
# ===========================================================================

DSL = """
{dsl_text}
"""
'''
    initial_program.write_text(new_content)
    wlog(f"已将 {initial_program.name} 更新为本轮最优 (val_bpb={val_bpb})")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run OpenEvolve optimizer search against a remote API",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--api-base", default=DEFAULT_API_BASE, help="Remote OpenAI-compatible API base; empty means read from .env")
    parser.add_argument("--api-key", default=DEFAULT_API_KEY, help="API key; empty means read from .env")
    parser.add_argument("--model", default=DEFAULT_API_MODEL, help="Remote model name used by OpenEvolve; empty means read from .env or env vars")
    parser.add_argument("--train-gpu", default=DEFAULT_TRAIN_GPUS, help="GPU pool for evaluator.py, comma-separated")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="OpenEvolve config path")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="Output dir, absolute or relative to openevolve_optimizer/")
    parser.add_argument("--max-iter", type=int, default=0, help="Override config.max_iterations; 0 keeps config value")
    parser.add_argument("--max-rounds", type=int, default=1, help="How many completed rounds to run; 0 means infinite")
    parser.add_argument("--parallel-evals", type=int, default=0, help="Override evaluator.parallel_evaluations")
    parser.add_argument("--temperature", type=float, default=None, help="Override llm.temperature")
    parser.add_argument("--max-tokens", type=int, default=None, help="Override llm.max_tokens")
    parser.add_argument("--llm-timeout", type=int, default=None, help="Override llm.timeout")
    parser.add_argument("--retries", type=int, default=None, help="Override llm.retries")
    parser.add_argument("--retry-delay", type=int, default=None, help="Override llm.retry_delay")
    parser.add_argument("--reasoning-effort", default="", help="Optional reasoning_effort passed to the API model")
    parser.add_argument("--fresh-start", action="store_true", help="Delete existing output-dir before the first run instead of resuming")
    parser.add_argument("--skip-keepalive", action="store_true", help="Do not launch GPU keepalive after the watchdog exits")
    parser.add_argument("--keepalive-gpus", default=DEFAULT_KEEPALIVE_GPUS, help="GPU ids passed to gpu_run.py after watchdog exit")
    parser.add_argument("--keepalive-conda-env", default=DEFAULT_KEEPALIVE_CONDA_ENV, help="Conda env used by the GPU keepalive command")
    parser.add_argument("--_child-run", action="store_true", help=argparse.SUPPRESS)
    return parser


def resolve_api_key(api_base: str, api_key: str) -> str:
    if api_key:
        return api_key
    if "api.openai.com" in api_base:
        raise SystemExit("OpenAI API requires AUTORESEARCH_API_KEY in .env, --api-key, or OPENAI_API_KEY")
    log("未提供 API key，回退为 dummy（适用于不校验 key 的 OpenAI-compatible 服务）", "WARN")
    return "dummy"


def start_openevolve_api(args: argparse.Namespace, log_file) -> subprocess.Popen:
    runtime = resolve_runtime_settings(args)
    api_base = runtime["api_base"]
    api_key = runtime["api_key"]
    model_name = runtime["model"]

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = args.train_gpu
    env["TRAIN_GPU_POOL"] = args.train_gpu
    env["TRAIN_GPU"] = args.train_gpu.split(",")[0]
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["AUTORESEARCH_API_BASE_RESOLVED"] = api_base
    env["AUTORESEARCH_API_KEY_RESOLVED"] = resolve_api_key(api_base, api_key)
    env["AUTORESEARCH_API_MODEL_RESOLVED"] = model_name
    for key in ["http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"]:
        env.pop(key, None)

    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--_child-run",
        "--config",
        args.config,
        "--output-dir",
        args.output_dir,
        "--train-gpu",
        args.train_gpu,
        "--max-rounds",
        str(args.max_rounds),
    ]
    if args.max_iter > 0:
        cmd.extend(["--max-iter", str(args.max_iter)])
    if args.parallel_evals > 0:
        cmd.extend(["--parallel-evals", str(args.parallel_evals)])
    if args.temperature is not None:
        cmd.extend(["--temperature", str(args.temperature)])
    if args.max_tokens is not None:
        cmd.extend(["--max-tokens", str(args.max_tokens)])
    if args.llm_timeout is not None:
        cmd.extend(["--llm-timeout", str(args.llm_timeout)])
    if args.retries is not None:
        cmd.extend(["--retries", str(args.retries)])
    if args.retry_delay is not None:
        cmd.extend(["--retry-delay", str(args.retry_delay)])
    if args.reasoning_effort:
        cmd.extend(["--reasoning-effort", args.reasoning_effort])

    log(
        f"启动 OpenEvolve(API): GPU池={args.train_gpu}  api_base={api_base}  "
        f"model={model_name}  max_iter={args.max_iter or 'config'}"
    )
    return subprocess.Popen(
        cmd,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        env=env,
        cwd=str(WORK_DIR),
        preexec_fn=os.setsid,
    )


def apply_llm_overrides(config_obj, args: argparse.Namespace, api_base: str, api_key: str, model_name: str) -> None:
    llm = config_obj.llm
    llm.api_base = api_base
    llm.api_key = api_key
    llm.primary_model = model_name
    llm.primary_model_weight = 1.0
    llm.secondary_model = None
    llm.secondary_model_weight = None
    llm.models = []
    llm.evaluator_models = []
    if args.temperature is not None:
        llm.temperature = args.temperature
    if args.max_tokens is not None:
        llm.max_tokens = args.max_tokens
    if args.llm_timeout is not None:
        llm.timeout = args.llm_timeout
    if args.retries is not None:
        llm.retries = args.retries
    if args.retry_delay is not None:
        llm.retry_delay = args.retry_delay
    if args.reasoning_effort:
        llm.reasoning_effort = args.reasoning_effort
    llm.rebuild_models()

    if args.max_iter > 0:
        config_obj.max_iterations = args.max_iter
    if args.parallel_evals > 0:
        config_obj.evaluator.parallel_evaluations = args.parallel_evals


async def child_run(args: argparse.Namespace) -> int:
    ensure_sys_path(WORK_DIR, OPENEVOLVE_DIR, DSL_COMPILER_DIR)
    os.chdir(OE_DIR)

    from openevolve.config import load_config
    from openevolve.controller import OpenEvolve
    from openevolve_optimizer.multi_agent.orchestrator import run_multi_agent_workflow

    config_path = resolve_oe_path(args.config)
    output_dir = resolve_oe_path(args.output_dir)
    api_base = os.environ.get("AUTORESEARCH_API_BASE_RESOLVED", args.api_base)
    api_key = os.environ.get("AUTORESEARCH_API_KEY_RESOLVED", args.api_key)
    model_name = os.environ.get("AUTORESEARCH_API_MODEL_RESOLVED", args.model)

    if not api_base:
        raise ValueError(f"Missing API base. Fill {ENV_FILE_PATH} or pass --api-base.")
    if not model_name:
        raise ValueError(f"Missing model name. Fill {ENV_FILE_PATH} or pass --model.")

    config_obj = load_config(str(config_path))
    apply_llm_overrides(config_obj, args, api_base, api_key, model_name)

    print(f"[api-runner] config      : {config_path}", flush=True)
    print(f"[api-runner] output_dir  : {output_dir}", flush=True)
    print(f"[api-runner] api_base    : {api_base}", flush=True)
    print(f"[api-runner] model       : {model_name}", flush=True)
    print(f"[api-runner] train_gpu   : {args.train_gpu}", flush=True)
    print(f"[api-runner] max_iter    : {config_obj.max_iterations}", flush=True)
    print(f"[api-runner] parallel_ev : {config_obj.evaluator.parallel_evaluations}", flush=True)

    if getattr(config_obj, "multi_agent", None) and config_obj.multi_agent.enable_multi_agent:
        ma_output_dir = output_dir
        if config_obj.multi_agent.output_subdir:
            ma_output_dir = output_dir / config_obj.multi_agent.output_subdir
        print(f"[api-runner] mode        : multi-agent", flush=True)
        print(f"[api-runner] ma_output   : {ma_output_dir}", flush=True)
        best_program = await run_multi_agent_workflow(
            config=config_obj,
            initial_program_path=str(OE_DIR / "initial_program.py"),
            evaluation_file=str(OE_DIR / "evaluator.py"),
            output_dir=str(ma_output_dir),
        )
        print("\n" + "=" * 60, flush=True)
        print("MULTI-AGENT WORKFLOW COMPLETE", flush=True)
        if best_program:
            bpb = best_program.metrics.get("val_bpb", "N/A")
            score = best_program.metrics.get("combined_score", 0.0)
            print(f"Best val_bpb : {bpb}", flush=True)
            print(f"Best score   : {score:.4f}", flush=True)
            print(best_program.code, flush=True)
        return 0

    controller = OpenEvolve(
        initial_program_path=str(OE_DIR / "initial_program.py"),
        evaluation_file=str(OE_DIR / "evaluator.py"),
        config=config_obj,
        output_dir=str(output_dir),
    )

    checkpoint_path = latest_checkpoint_path(output_dir)
    if checkpoint_path:
        print(f"[api-runner] 从 checkpoint 续跑: {checkpoint_path}", flush=True)

    best_program = await controller.run(checkpoint_path=checkpoint_path)
    print("\n" + "=" * 60, flush=True)
    print("EVOLUTION COMPLETE", flush=True)
    if best_program:
        bpb = best_program.metrics.get("val_bpb", "N/A")
        score = best_program.metrics.get("combined_score", 0.0)
        print(f"Best val_bpb : {bpb}", flush=True)
        print(f"Best score   : {score:.4f}", flush=True)
        print(best_program.code, flush=True)
    return 0


def parent_main(args: argparse.Namespace) -> int:
    runtime = resolve_runtime_settings(args)
    api_base = runtime["api_base"]
    model_name = runtime["model"]
    env_path = runtime["env_path"]
    env_exists = bool(runtime["env_exists"])

    if not api_base:
        raise SystemExit(f"Missing API base. Fill {env_path} with AUTORESEARCH_API_BASE=...")
    if not model_name:
        raise SystemExit(f"Missing model name. Fill {env_path} with AUTORESEARCH_API_MODEL=... or pass --model.")
    resolve_api_key(api_base, runtime["api_key"])

    output_dir = resolve_oe_path(args.output_dir)
    if args.fresh_start and output_dir.exists():
        shutil.rmtree(output_dir)
        log(f"已删除旧输出目录: {output_dir}")

    os.makedirs(LOG_DIR, exist_ok=True)
    wdog_log, wdog_path = open_log("watchdog_oe_api")

    def wlog(msg: str, level: str = "INFO") -> None:
        line = log(msg, level)
        wdog_log.write(line + "\n")
        wdog_log.flush()

    wlog("=" * 68)
    wlog("OpenEvolve API Watchdog 启动")
    wlog(f"  工作目录        : {WORK_DIR}")
    wlog(f"  .env 路径       : {env_path} ({'存在' if env_exists else '不存在'})")
    wlog(f"  OE 目录         : {OE_DIR}")
    wlog(f"  config          : {resolve_oe_path(args.config)}")
    wlog(f"  output_dir      : {output_dir}")
    wlog(f"  api_base        : {api_base}")
    wlog(f"  model           : {model_name}")
    wlog(f"  train_gpu       : {args.train_gpu}")
    wlog(f"  max_iter        : {args.max_iter if args.max_iter else '使用 config.yaml'}")
    wlog(f"  max_rounds      : {args.max_rounds}")
    if args.skip_keepalive:
        wlog("  keepalive       : disabled")
    else:
        wlog(
            "  keepalive       : "
            f"conda activate {args.keepalive_conda_env}; "
            f"python {resolve_keepalive_script()} {args.keepalive_gpus}"
        )
    wlog(f"  Watchdog 日志   : {wdog_path}")
    wlog("=" * 68)

    oe_proc: subprocess.Popen | None = None
    oe_log = None
    oe_failures = 0
    oe_round = 0
    _shutdown = [False]
    keepalive_started = [False]

    def maybe_launch_keepalive(reason: str) -> None:
        if keepalive_started[0]:
            return
        if args.skip_keepalive:
            keepalive_started[0] = True
            wlog(f"退出原因: {reason}；keepalive 已跳过。")
            return

        wlog(f"退出原因: {reason}；准备启动 GPU keepalive。")
        keepalive_started[0] = launch_keepalive(args, wlog)

    def shutdown(signum, frame):
        wlog("收到终止信号，正在关闭...", "WARN")
        _shutdown[0] = True
        kill_proc(oe_proc, "OpenEvolve(API)")

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    initial_program = OE_DIR / "initial_program.py"
    exit_reason = "watchdog main loop completed"

    try:
        oe_log, op = open_log("openevolve_api")
        wlog(f"OpenEvolve 日志 -> {op}")
        oe_proc = start_openevolve_api(args, oe_log)

        while not _shutdown[0]:
            time.sleep(MONITOR_INTERVAL)
            if oe_proc is None:
                continue

            if oe_proc.poll() is None:
                wlog(f"状态  OpenEvolve=running  oe_fails={oe_failures}")
                continue

            exit_code = oe_proc.returncode
            if exit_code == 0:
                oe_round += 1
                wlog(f"OpenEvolve 第 {oe_round} 轮正常完成（exit=0）。")
                if args.max_rounds > 0 and oe_round >= args.max_rounds:
                    exit_reason = f"completed {oe_round} round(s)"
                    break

                archive_and_reset(oe_round, output_dir, initial_program, wlog)
                time.sleep(10)
                if oe_log:
                    oe_log.close()
                oe_log, op = open_log("openevolve_api")
                wlog(f"第 {oe_round + 1} 轮 OpenEvolve -> 日志: {op}")
                oe_proc = start_openevolve_api(args, oe_log)
                oe_failures = 0
                continue

            oe_failures += 1
            delay = backoff(oe_failures)
            wlog(
                f"OpenEvolve 崩溃（exit={exit_code}，第 {oe_failures} 次），"
                f"{delay:.0f}s 后重启...",
                "WARN",
            )
            time.sleep(delay)
            if oe_log:
                oe_log.close()
            oe_log, op = open_log("openevolve_api")
            wlog(f"重启 OpenEvolve -> 日志: {op}")
            oe_proc = start_openevolve_api(args, oe_log)
    except Exception:
        exit_reason = "watchdog crashed with exception"
        raise
    finally:
        if _shutdown[0] and exit_reason == "watchdog main loop completed":
            exit_reason = "received termination signal"
        wlog("Watchdog 主循环结束，清理进程...")
        kill_proc(oe_proc, "OpenEvolve(API)")
        if oe_log:
            oe_log.close()
        maybe_launch_keepalive(exit_reason)
        wdog_log.close()
    return 0


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args._child_run:
        return asyncio.run(child_run(args))
    return parent_main(args)


if __name__ == "__main__":
    raise SystemExit(main())
