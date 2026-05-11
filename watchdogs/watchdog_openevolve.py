"""
watchdog_openevolve.py — 同时管理 vLLM 服务 + OpenEvolve DSL 优化器搜索
=========================================================================

GPU 分配（默认）：
  vLLM     → GPU 4,5,6,7  (tensor-parallel-size=4，推理 Qwen3-Coder-30B)
  训练评估  → GPU 0,1,2,3   (evaluator.py 从 GPU 池动态分配并发 evaluation)

职责：
  1. 启动 vLLM 服务（若未运行），等待就绪
  2. 启动 OpenEvolve 进化搜索（自动从最新 checkpoint 续跑）
  3. 持续监控两个进程，任一崩溃则自动重启
     - vLLM 崩溃  → 重启 vLLM，等待就绪，再重启 OpenEvolve
     - OpenEvolve 崩溃 → 直接重启（从 checkpoint 恢复）
  4. 优雅处理 Ctrl+C（同时终止两个进程）

用法：
  cd autoresearch
  uv run watchdog_openevolve.py                      # 默认配置
  uv run watchdog_openevolve.py --vllm-gpus 4,5,6,7 # 指定 vLLM GPU
  uv run watchdog_openevolve.py --train-gpu 0,1,2,3  # 指定训练 GPU 池
  uv run watchdog_openevolve.py --skip-vllm          # vLLM 已在外部运行
  uv run watchdog_openevolve.py --max-iter 500       # 覆盖进化轮数
"""

import os
import sys
import time
import signal
import argparse
import datetime
import subprocess
import urllib.request
import urllib.error

# ---------------------------------------------------------------------------
# 路径与常量
# ---------------------------------------------------------------------------

WORK_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if WORK_DIR not in sys.path:
    sys.path.insert(0, WORK_DIR)

from runtime.repo_paths import (
    DEFAULT_SERVED_MODEL_NAME,
    DEFAULT_VLLM_BIN,
    DEFAULT_VLLM_MODEL,
    DSL_COMPILER_DIR as DSL_COMPILER_DIR_PATH,
    OPENEVOLVE_DIR as OPENEVOLVE_DIR_PATH,
)

OE_DIR     = os.path.join(WORK_DIR, "openevolve_optimizer")
LOG_DIR    = os.path.join(WORK_DIR, "experiments", "watchdog_logs")

MODEL_PATH = DEFAULT_VLLM_MODEL
VLLM_BIN   = DEFAULT_VLLM_BIN
OPENEVOLVE_DIR = str(OPENEVOLVE_DIR_PATH)
DSL_COMPILER_DIR = str(DSL_COMPILER_DIR_PATH)

DEFAULT_VLLM_GPUS  = "4,5,6,7"
DEFAULT_TRAIN_GPUS = "0,1,2,3"   # 4 块训练卡，各跑一个并发评估

# 重启退避
RESTART_BASE_DELAY = 15    # 秒
RESTART_MAX_DELAY  = 180   # 秒

# vLLM 启动超时（4 卡加载 30B 模型需要较长时间）
VLLM_READY_TIMEOUT = 600   # 秒
VLLM_HEALTH_POLL   = 5     # 健康轮询间隔

MONITOR_INTERVAL = 10      # 主循环监控间隔（秒）


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

def ts():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg, level="INFO"):
    line = f"[{ts()}] [{level:5s}] {msg}"
    print(line, flush=True)
    return line


def open_log(name):
    os.makedirs(LOG_DIR, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    path  = os.path.join(LOG_DIR, f"{stamp}_{name}.log")
    fh    = open(path, "w", buffering=1)  # line-buffered
    return fh, path


def vllm_healthy(port: int) -> bool:
    try:
        with urllib.request.urlopen(
            f"http://localhost:{port}/v1/models", timeout=3
        ) as r:
            return r.status == 200
    except Exception:
        return False


def wait_vllm_ready(port: int, timeout: int = VLLM_READY_TIMEOUT) -> bool:
    t0 = time.time()
    log(f"等待 vLLM 就绪（port={port}，超时 {timeout}s）...")
    while time.time() - t0 < timeout:
        if vllm_healthy(port):
            log(f"vLLM 已就绪（用时 {time.time()-t0:.0f}s）")
            return True
        time.sleep(VLLM_HEALTH_POLL)
    log(f"vLLM 等待超时（{timeout}s）", "WARN")
    return False


def kill_proc(proc, name: str, timeout: int = 15):
    """优雅终止进程（SIGTERM → SIGKILL）。"""
    if proc is None or proc.poll() is not None:
        return
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGTERM)
        log(f"  SIGTERM → {name} (pid={proc.pid}, pgid={pgid})")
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
    """指数退避延迟（秒）。"""
    delay = min(RESTART_BASE_DELAY * (2 ** max(0, n_failures - 1)),
                RESTART_MAX_DELAY)
    return delay


# ---------------------------------------------------------------------------
# 进程启动
# ---------------------------------------------------------------------------

def start_vllm(port: int, vllm_gpus: str, gpu_util: float, model_path: str,
               vllm_bin: str, max_model_len: int, extra_args: str,
               log_file) -> subprocess.Popen:
    tp_size = len(vllm_gpus.split(","))
    cmd = [
        vllm_bin, "serve", model_path,
        "--served-model-name",     DEFAULT_SERVED_MODEL_NAME,
        "--port",                   str(port),
        "--tensor-parallel-size",   str(tp_size),
        "--gpu-memory-utilization", str(gpu_util),
        "--max-model-len",          str(max_model_len),
        "--trust-remote-code",
        "--disable-log-requests",
    ]
    if extra_args:
        cmd.extend(extra_args.split())

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = vllm_gpus
    for k in ["http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"]:
        env.pop(k, None)
    env["HF_HUB_OFFLINE"] = "1"

    log(f"启动 vLLM: GPU={vllm_gpus}  tp={tp_size}  port={port}  gpu_util={gpu_util}")
    return subprocess.Popen(
        cmd,
        stdout=log_file, stderr=subprocess.STDOUT,
        env=env, cwd=WORK_DIR,
        preexec_fn=os.setsid,
    )


def start_openevolve(port: int, train_gpu: str, max_iter: int,
                     log_file) -> subprocess.Popen:
    """
    以独立子进程运行 OpenEvolve。
    若 openevolve_results/ 中已有 checkpoint，自动续跑。
    """
    # 内联 Python 启动脚本——直接使用 Controller API 以支持 checkpoint 续跑
    runner_code = f"""
import sys, os, asyncio
sys.path.insert(0, {repr(OPENEVOLVE_DIR)})
sys.path.insert(0, {repr(DSL_COMPILER_DIR)})

os.chdir({repr(OE_DIR)})

from openevolve.config import load_config
from openevolve.controller import OpenEvolve

async def main():
    config_obj = load_config('config.yaml')

    controller = OpenEvolve(
        initial_program_path='initial_program.py',
        evaluation_file='evaluator.py',
        config=config_obj,
        output_dir='openevolve_results',
    )

    # 自动查找最新 checkpoint，有则续跑，无则从 initial_program 开始
    checkpoint_path = None
    ckpt_dir = os.path.join('openevolve_results', 'checkpoints')
    if os.path.exists(ckpt_dir):
        try:
            ckpts = [d for d in os.listdir(ckpt_dir) if d.startswith('checkpoint_')]
            ckpts.sort(key=lambda x: int(x.split('_')[1]))
            if ckpts:
                checkpoint_path = os.path.join(ckpt_dir, ckpts[-1])
                print(f"[runner] 从 checkpoint 续跑: {{checkpoint_path}}", flush=True)
        except Exception as e:
            print(f"[runner] checkpoint 查找失败: {{e}}，从头开始", flush=True)

    best_program = await controller.run(checkpoint_path=checkpoint_path)

    print("\\n" + "="*60)
    print("EVOLUTION COMPLETE")
    if best_program:
        bpb   = best_program.metrics.get('val_bpb', 'N/A')
        score = best_program.metrics.get('combined_score', 0.0)
        print(f"Best val_bpb : {{bpb}}")
        print(f"Best score   : {{score:.4f}}")
        print(best_program.code)

asyncio.run(main())
"""

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"]    = train_gpu      # OE 进程可见所有训练 GPU
    env["TRAIN_GPU_POOL"]          = train_gpu      # evaluator.py GPU 池（动态分配）
    env["TRAIN_GPU"]               = train_gpu.split(",")[0]  # 单卡退化兼容
    env["VLLM_BASE_URL"]           = f"http://localhost:{port}/v1"
    env["AUTORESEARCH_SERVED_MODEL_NAME"] = DEFAULT_SERVED_MODEL_NAME
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    for k in ["http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"]:
        env.pop(k, None)

    log(f"启动 OpenEvolve: GPU池={train_gpu}  vLLM=http://localhost:{port}/v1  "
        f"max_iter={max_iter}")

    proc = subprocess.Popen(
        [sys.executable, "-c", runner_code],
        stdout=log_file, stderr=subprocess.STDOUT,
        env=env, cwd=OE_DIR,
        preexec_fn=os.setsid,
    )
    return proc


# ---------------------------------------------------------------------------
# 主循环
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="vLLM + OpenEvolve DSL 搜索 Watchdog",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--vllm-gpus",    default=DEFAULT_VLLM_GPUS,
                        help="vLLM GPU，逗号分隔（tp-size=卡数）")
    parser.add_argument("--train-gpu",    default=DEFAULT_TRAIN_GPUS,
                        help="训练 / 评估使用的 GPU（逗号分隔多卡，各跑一个并发评估）")
    parser.add_argument("--vllm-port",    type=int,   default=8000)
    parser.add_argument("--gpu-util",     type=float, default=0.90,
                        help="vLLM 每卡显存占比")
    parser.add_argument("--model-path",   default=MODEL_PATH,
                        help="vLLM 使用的模型 ID 或本地路径")
    parser.add_argument("--vllm-bin",     default=VLLM_BIN,
                        help="vllm 可执行文件路径")
    parser.add_argument("--max-model-len",type=int,   default=32768)
    parser.add_argument("--vllm-args",    default="",
                        help="附加 vLLM 参数（字符串）")
    parser.add_argument("--max-iter",     type=int,   default=0,
                        help="OpenEvolve 最大迭代数（0=使用 config.yaml 里的值）")
    parser.add_argument("--skip-vllm",   action="store_true",
                        help="vLLM 已在外部运行，跳过启动")
    parser.add_argument("--max-rounds",  type=int, default=0,
                        help="最大进化轮数（0=无限循环）")
    args = parser.parse_args()

    os.makedirs(LOG_DIR, exist_ok=True)
    wdog_log, wdog_path = open_log("watchdog_oe")

    def wlog(msg, level="INFO"):
        line = log(msg, level)
        wdog_log.write(line + "\n")
        wdog_log.flush()

    wlog("=" * 62)
    wlog("OpenEvolve Watchdog 启动")
    wlog(f"  工作目录        : {WORK_DIR}")
    wlog(f"  OE 目录         : {OE_DIR}")
    wlog(f"  vLLM GPU        : {args.vllm_gpus}")
    wlog(f"  训练 GPU        : {args.train_gpu}")
    wlog(f"  vLLM 端口       : {args.vllm_port}")
    wlog(f"  model_path      : {args.model_path}")
    wlog(f"  vllm_bin        : {args.vllm_bin}")
    wlog(f"  每卡显存占比    : {args.gpu_util}")
    wlog(f"  max_iter 覆盖   : {args.max_iter if args.max_iter else '使用 config.yaml'}")
    wlog(f"  skip_vllm       : {args.skip_vllm}")
    wlog(f"  Watchdog 日志   : {wdog_path}")
    wlog("=" * 62)

    # 可选：覆盖 config.yaml 中的 max_iterations
    if args.max_iter > 0:
        _patch_max_iter(args.max_iter)

    # ── 状态变量 ─────────────────────────────────────────────────────────────
    vllm_proc = None
    oe_proc   = None
    vllm_log  = None
    oe_log    = None

    vllm_failures = 0
    oe_failures   = 0
    oe_round      = 0   # 已完成的轮数

    # ── 信号处理 ──────────────────────────────────────────────────────────────
    _shutdown = [False]

    def shutdown(signum, frame):
        wlog("收到终止信号，正在关闭...", "WARN")
        _shutdown[0] = True
        wlog("  终止 OpenEvolve...", "INFO")
        kill_proc(oe_proc,   "OpenEvolve")
        wlog("  终止 vLLM...", "INFO")
        kill_proc(vllm_proc, "vLLM")
        wdog_log.close()
        sys.exit(0)

    signal.signal(signal.SIGINT,  shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    # ── Step 1: 启动 vLLM ────────────────────────────────────────────────────
    if not args.skip_vllm:
        vllm_log, vp = open_log("vllm")
        wlog(f"vLLM 日志 → {vp}")
        vllm_proc = start_vllm(
            args.vllm_port, args.vllm_gpus, args.gpu_util, args.model_path, args.vllm_bin,
            args.max_model_len, args.vllm_args, vllm_log,
        )
        if not wait_vllm_ready(args.vllm_port):
            wlog("vLLM 启动失败，退出", "ERROR")
            kill_proc(vllm_proc, "vLLM")
            sys.exit(1)
    else:
        wlog("--skip-vllm: 跳过 vLLM 启动，假设已就绪")
        if not vllm_healthy(args.vllm_port):
            wlog(f"警告：port {args.vllm_port} 上未检测到 vLLM 服务！", "WARN")

    # ── Step 2: 启动 OpenEvolve ───────────────────────────────────────────────
    oe_log, op = open_log("openevolve")
    wlog(f"OpenEvolve 日志 → {op}")
    oe_proc = start_openevolve(
        args.vllm_port, args.train_gpu, args.max_iter, oe_log,
    )

    wlog("进入监控循环（Ctrl+C 退出）...")

    # ── 主监控循环 ────────────────────────────────────────────────────────────
    while not _shutdown[0]:
        time.sleep(MONITOR_INTERVAL)

        # ── 检查 vLLM ────────────────────────────────────────────────────────
        vllm_dead = (
            not args.skip_vllm
            and vllm_proc is not None
            and vllm_proc.poll() is not None
        )
        # 进程存活但 API 不响应（卡死）
        vllm_unresponsive = (
            not args.skip_vllm
            and not vllm_dead
            and not vllm_healthy(args.vllm_port)
        )

        if vllm_dead or vllm_unresponsive:
            reason = "进程退出" if vllm_dead else "API 无响应"
            vllm_failures += 1
            delay = backoff(vllm_failures)
            wlog(f"vLLM 异常（{reason}，第 {vllm_failures} 次），"
                 f"{delay:.0f}s 后重启...", "WARN")

            # 先停止 OpenEvolve（避免它继续调用已死的 vLLM）
            kill_proc(oe_proc, "OpenEvolve")

            time.sleep(delay)

            # 重启 vLLM
            if vllm_log:
                vllm_log.close()
            vllm_log, vp = open_log("vllm")
            wlog(f"重启 vLLM → 日志: {vp}")
            vllm_proc = start_vllm(
                args.vllm_port, args.vllm_gpus, args.gpu_util, args.model_path, args.vllm_bin,
                args.max_model_len, args.vllm_args, vllm_log,
            )
            if not wait_vllm_ready(args.vllm_port):
                wlog("vLLM 重启后仍未就绪，继续等待下次循环", "WARN")
                continue

            vllm_failures = 0
            wlog("vLLM 重启成功，重启 OpenEvolve...")

            # 重启 OpenEvolve（从 checkpoint 续跑）
            if oe_log:
                oe_log.close()
            oe_log, op = open_log("openevolve")
            wlog(f"重启 OpenEvolve → 日志: {op}")
            oe_proc = start_openevolve(
                args.vllm_port, args.train_gpu, args.max_iter, oe_log,
            )
            continue

        # ── 检查 OpenEvolve ───────────────────────────────────────────────────
        if oe_proc is not None and oe_proc.poll() is not None:
            exit_code = oe_proc.returncode
            oe_failures += 1

            if exit_code == 0:
                oe_round += 1
                wlog(f"OpenEvolve 第 {oe_round} 轮正常完成（exit=0）。", "INFO")

                # ── 归档结果、更新初始程序、准备下一轮 ──────────────────────────
                _archive_and_reset(oe_round, wlog)

                if args.max_rounds > 0 and oe_round >= args.max_rounds:
                    wlog(f"已完成 {oe_round} 轮（max_rounds={args.max_rounds}），退出。")
                    break

                wlog(f"准备启动第 {oe_round + 1} 轮进化...")
                time.sleep(10)

                if oe_log:
                    oe_log.close()
                oe_log, op = open_log("openevolve")
                wlog(f"第 {oe_round + 1} 轮 OpenEvolve → 日志: {op}")
                oe_proc = start_openevolve(
                    args.vllm_port, args.train_gpu, args.max_iter, oe_log,
                )
                oe_failures = 0
                continue

            delay = backoff(oe_failures)
            wlog(f"OpenEvolve 崩溃（exit={exit_code}，第 {oe_failures} 次），"
                 f"{delay:.0f}s 后重启...", "WARN")
            time.sleep(delay)

            # 重启 OpenEvolve（从 checkpoint 续跑）
            if oe_log:
                oe_log.close()
            oe_log, op = open_log("openevolve")
            wlog(f"重启 OpenEvolve → 日志: {op}")
            oe_proc = start_openevolve(
                args.vllm_port, args.train_gpu, args.max_iter, oe_log,
            )
            oe_failures = 0  # 重置（已重启）
            continue

        # ── 定期状态汇报 ──────────────────────────────────────────────────────
        vllm_ok = args.skip_vllm or vllm_healthy(args.vllm_port)
        oe_alive = oe_proc is not None and oe_proc.poll() is None
        wlog(f"状态  vLLM={'✓' if vllm_ok else '✗'}  "
             f"OpenEvolve={'running' if oe_alive else 'stopped'}  "
             f"vllm_fails={vllm_failures}  oe_fails={oe_failures}")

    # ── 退出清理 ──────────────────────────────────────────────────────────────
    wlog("Watchdog 主循环结束，清理进程...")
    kill_proc(oe_proc,   "OpenEvolve")
    if not args.skip_vllm:
        kill_proc(vllm_proc, "vLLM")
    if oe_log:
        oe_log.close()
    if vllm_log:
        vllm_log.close()
    wdog_log.close()
    wlog("Watchdog 退出。")


# ---------------------------------------------------------------------------
# 辅助：覆盖 config.yaml 中的 max_iterations
# ---------------------------------------------------------------------------

def _patch_max_iter(max_iter: int):
    """运行时修补 config.yaml 里的 max_iterations（原地写回）。"""
    import re
    cfg_path = os.path.join(OE_DIR, "config.yaml")
    with open(cfg_path) as f:
        content = f.read()
    patched = re.sub(
        r"^max_iterations:\s*\d+",
        f"max_iterations: {max_iter}",
        content,
        flags=re.MULTILINE,
    )
    if patched != content:
        with open(cfg_path, "w") as f:
            f.write(patched)
        log(f"已将 config.yaml max_iterations 覆盖为 {max_iter}")


# ---------------------------------------------------------------------------
# 辅助：归档上一轮结果，更新 initial_program.py，清空 checkpoint 准备新轮
# ---------------------------------------------------------------------------

def _archive_and_reset(round_num: int, wlog_fn=None):
    """
    每轮进化正常完成后调用：
    1. 读取本轮最优程序（best_program.py）及指标
    2. 将 openevolve_results/ 归档到 openevolve_results_round_N/
    3. 用本轮最优程序替换 initial_program.py（作为下一轮起点）
    4. 删除旧 openevolve_results/（OpenEvolve 下轮将从 initial_program 全新开始）
    """
    import shutil, json, re, datetime

    def wlog(msg, level="INFO"):
        if wlog_fn:
            wlog_fn(msg, level)
        else:
            log(msg, level)

    results_dir = os.path.join(OE_DIR, "openevolve_results")
    best_py     = os.path.join(results_dir, "best", "best_program.py")
    best_info   = os.path.join(results_dir, "best", "best_program_info.json")

    # ── 读取最优指标 ──────────────────────────────────────────────────────
    best_metrics = {}
    if os.path.exists(best_info):
        try:
            with open(best_info) as f:
                info = json.load(f)
            best_metrics = info.get("metrics", {})
            val_bpb = best_metrics.get("val_bpb", "?")
            score   = best_metrics.get("combined_score", "?")
            wlog(f"本轮最优: val_bpb={val_bpb}  combined_score={score}", "INFO")
        except Exception as e:
            wlog(f"读取 best_program_info.json 失败: {e}", "WARN")

    # ── 归档 openevolve_results/ ─────────────────────────────────────────
    stamp    = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    archive  = os.path.join(OE_DIR, f"openevolve_results_round{round_num:02d}_{stamp}")
    if os.path.exists(results_dir):
        try:
            shutil.move(results_dir, archive)
            wlog(f"已归档到 {archive}")
        except Exception as e:
            wlog(f"归档失败: {e}，尝试直接删除 checkpoints...", "WARN")
            ckpt_dir = os.path.join(results_dir, "checkpoints")
            if os.path.exists(ckpt_dir):
                shutil.rmtree(ckpt_dir, ignore_errors=True)

    # ── 更新 initial_program.py（用本轮最优 DSL）─────────────────────────
    initial_py = os.path.join(OE_DIR, "initial_program.py")
    if os.path.exists(best_py):
        try:
            with open(best_py) as f:
                best_code = f.read()

            # 提取 DSL 文本
            m = re.search(r'DSL\s*=\s*"""(.*?)"""', best_code, re.DOTALL)
            if m:
                dsl_text = m.group(1).strip()
                val_bpb  = best_metrics.get("val_bpb", "unknown")
                n_states = int(best_metrics.get("n_states", 0))

                new_content = f'''\
# ===========================================================================
# DSL Optimizer Program — evolved by OpenEvolve
# ===========================================================================
# RULES FOR THE LLM:
#   1. Only modify the DSL text inside the triple-quoted DSL string.
#   2. Keep the triple-quoted DSL string wrapper exactly as-is.
#   3. Do NOT add Python code outside the string.
#   4. The DSL will be compiled → PyTorch optimizer and evaluated in fixed-step
#      multiscale stages: 60M -> 130M -> 350M -> 1B.
# ===========================================================================
# Starting point for round {round_num + 1} (best from round {round_num}):
#   val_bpb = {val_bpb}  ({n_states} optimizer state(s))
#   Goal: improve cross-scale robustness and Pareto efficiency, not just one
#   small-model score.
#
# PRIORITY directions with high transfer potential:
#   - Nesterov + polar lookahead
#   - Reduced row/col-state scaling
#   - state_block + reproducible MAGMA / module SkipUpdate
#   - Block/tiled or low-rank preconditioners with controlled memory
# ===========================================================================

DSL = """
{dsl_text}
"""
'''
                with open(initial_py, "w") as f:
                    f.write(new_content)
                wlog(f"已将 initial_program.py 更新为本轮最优 (val_bpb={val_bpb})")
            else:
                wlog("未找到 DSL 文本，initial_program.py 保持不变", "WARN")
        except Exception as e:
            wlog(f"更新 initial_program.py 失败: {e}", "WARN")
    else:
        wlog("未找到 best_program.py，initial_program.py 保持不变", "WARN")


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    main()
