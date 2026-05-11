"""
watchdog.py — 同时管理 vLLM 服务 + DSL 优化器 Agent
=====================================================

GPU 分配（默认）：
  vLLM  → GPU 4,5,6,7  (tensor-parallel-size=4，4 卡并行推理 Qwen30B)
  训练  → GPU 0         (单卡，train_dsl.py)

职责：
  1. 启动 vLLM 服务（若未运行），等待就绪
  2. 启动 dsl_agent.py 迭代设计循环
  3. 持续监控两个进程，任一崩溃则自动重启
  4. 优雅处理 Ctrl+C（同时终止两个进程）

用法：
  cd autoresearch
  uv run watchdog.py                           # 默认：vLLM=4567, 训练=0
  uv run watchdog.py --vllm-gpus 4,5,6,7      # 显式指定 vLLM GPU
  uv run watchdog.py --train-gpu 0             # 显式指定训练 GPU
  uv run watchdog.py --gpu-util 0.85           # 调整每卡 vLLM 显存占比
  uv run watchdog.py --vllm-port 8001          # 换端口
  uv run watchdog.py --skip-vllm               # vLLM 已在外部运行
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
# 配置
# ---------------------------------------------------------------------------

WORK_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if WORK_DIR not in sys.path:
    sys.path.insert(0, WORK_DIR)

from runtime.repo_paths import DEFAULT_SERVED_MODEL_NAME, DEFAULT_VLLM_BIN, DEFAULT_VLLM_MODEL

LOG_DIR    = os.path.join(WORK_DIR, "experiments", "watchdog_logs")
MODEL_PATH = DEFAULT_VLLM_MODEL
VLLM_BIN   = DEFAULT_VLLM_BIN

# 默认 GPU 分配
DEFAULT_VLLM_GPUS  = "4,5,6,7"   # vLLM 使用的 GPU（逗号分隔）
DEFAULT_TRAIN_GPU  = "0"          # 训练使用的 GPU

# 重启等待时间（指数退避上限）
RESTART_BASE_DELAY  = 10    # 秒
RESTART_MAX_DELAY   = 120   # 秒
VLLM_READY_TIMEOUT  = 600   # vLLM 启动超时（秒，4 卡加载 30B 模型需要更长时间）
VLLM_HEALTH_POLL    = 5     # 健康检查间隔（秒）
MONITOR_INTERVAL    = 5     # 主循环监控间隔（秒）


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------

def ts():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg, level="INFO"):
    line = f"[{ts()}] [{level}] {msg}"
    print(line, flush=True)
    return line


def open_log_file(name):
    os.makedirs(LOG_DIR, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    path  = os.path.join(LOG_DIR, f"{stamp}_{name}.log")
    return open(path, "w", buffering=1), path   # line-buffered


def vllm_is_ready(port):
    """检查 vLLM 是否已就绪（GET /v1/models 返回 200）。"""
    try:
        with urllib.request.urlopen(
            f"http://localhost:{port}/v1/models", timeout=3
        ) as r:
            return r.status == 200
    except Exception:
        return False


def wait_for_vllm(port, timeout=VLLM_READY_TIMEOUT):
    """阻塞等待 vLLM 就绪，超时返回 False。"""
    t0 = time.time()
    log(f"等待 vLLM 服务就绪（port={port}，最多 {timeout}s）...")
    while time.time() - t0 < timeout:
        if vllm_is_ready(port):
            log(f"vLLM 服务已就绪（{time.time()-t0:.0f}s）")
            return True
        time.sleep(VLLM_HEALTH_POLL)
    log(f"vLLM 等待超时（{timeout}s）", "WARN")
    return False


# ---------------------------------------------------------------------------
# 进程启动
# ---------------------------------------------------------------------------

def start_vllm(port, vllm_gpus, gpu_util, model_path, vllm_bin, max_model_len, extra_args, log_file):
    # tensor-parallel-size = 卡数
    tp_size = len(vllm_gpus.split(","))
    cmd = [
        vllm_bin, "serve", model_path,
        "--served-model-name",      DEFAULT_SERVED_MODEL_NAME,
        "--port",                    str(port),
        "--tensor-parallel-size",    str(tp_size),
        "--gpu-memory-utilization",  str(gpu_util),
        "--max-model-len",           str(max_model_len),
        "--trust-remote-code",
        "--disable-log-requests",
    ]
    if extra_args:
        cmd.extend(extra_args.split())

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = vllm_gpus   # ← vLLM 专用 GPU
    for k in ["http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"]:
        env.pop(k, None)
    env["HF_HUB_OFFLINE"] = "1"

    log(f"启动 vLLM: CUDA_VISIBLE_DEVICES={vllm_gpus}  tp={tp_size}  "
        f"gpu_util={gpu_util}  port={port}")
    log(f"  cmd: {' '.join(cmd)}")

    proc = subprocess.Popen(
        cmd,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        env=env,
        cwd=WORK_DIR,
        preexec_fn=os.setsid,   # 新进程组，方便 kill
    )
    return proc


def start_agent(port, train_gpu, extra_agent_args, log_file):
    env = os.environ.copy()
    env["VLLM_BASE_URL"]       = f"http://localhost:{port}/v1"
    env["CUDA_VISIBLE_DEVICES"] = train_gpu   # ← 训练专用 GPU
    env["TRAIN_GPU"]            = "0"         # train_dsl.py 内部用 0 即可（已经由 CVD 隔离）
    # Reduce CUDA allocator fragmentation to avoid OOM when torch.compile
    # generates new Triton kernels for each DSL optimizer variant.
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    for k in ["http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"]:
        env.pop(k, None)

    cmd = [sys.executable, "agent/dsl_agent.py"]
    if extra_agent_args:
        cmd.extend(extra_agent_args.split())

    log(f"启动 DSL Agent: CUDA_VISIBLE_DEVICES={train_gpu}  vLLM_URL=http://localhost:{port}/v1")
    log(f"  cmd: {' '.join(cmd)}")

    proc = subprocess.Popen(
        cmd,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        env=env,
        cwd=WORK_DIR,
        preexec_fn=os.setsid,
    )
    return proc


def kill_proc(proc, name, timeout=10):
    """优雅地终止进程（SIGTERM → SIGKILL）。"""
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        log(f"发送 SIGTERM 到 {name} (pgid={os.getpgid(proc.pid)})")
    except (ProcessLookupError, PermissionError):
        pass
    try:
        proc.wait(timeout=timeout)
        log(f"{name} 已终止")
    except subprocess.TimeoutExpired:
        log(f"{name} 未响应 SIGTERM，发送 SIGKILL", "WARN")
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# 主循环
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="vLLM + DSL Agent Watchdog",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--vllm-gpus",    type=str,   default=DEFAULT_VLLM_GPUS,
                        help="vLLM 使用的 GPU，逗号分隔（tensor-parallel-size 自动等于卡数）")
    parser.add_argument("--train-gpu",    type=str,   default=DEFAULT_TRAIN_GPU,
                        help="训练使用的 GPU（单卡）")
    parser.add_argument("--vllm-port",    type=int,   default=8000)
    parser.add_argument("--gpu-util",     type=float, default=0.90,
                        help="每张 vLLM 卡的显存占比（4 卡时可设高一些）")
    parser.add_argument("--model-path",   type=str,   default=MODEL_PATH,
                        help="vLLM 使用的模型 ID 或本地路径")
    parser.add_argument("--vllm-bin",     type=str,   default=VLLM_BIN,
                        help="vllm 可执行文件路径")
    parser.add_argument("--max-model-len",type=int,   default=32768)
    parser.add_argument("--vllm-args",    type=str,   default="",
                        help="附加 vLLM 命令行参数（字符串）")
    parser.add_argument("--agent-args",   type=str,   default="",
                        help="附加 dsl_agent.py 命令行参数（字符串）")
    parser.add_argument("--skip-vllm",    action="store_true",
                        help="跳过 vLLM 启动（假设已在外部运行）")
    args = parser.parse_args()

    os.makedirs(LOG_DIR, exist_ok=True)
    wdog_log, wdog_path = open_log_file("watchdog")

    def wlog(msg, level="INFO"):
        line = log(msg, level)
        wdog_log.write(line + "\n")

    tp_size = len(args.vllm_gpus.split(","))
    wlog("=" * 60)
    wlog("Watchdog 启动")
    wlog(f"  工作目录       : {WORK_DIR}")
    wlog(f"  vLLM GPU       : {args.vllm_gpus}  (tensor-parallel-size={tp_size})")
    wlog(f"  训练 GPU       : {args.train_gpu}")
    wlog(f"  vLLM 端口      : {args.vllm_port}")
    wlog(f"  model_path     : {args.model_path}")
    wlog(f"  vllm_bin       : {args.vllm_bin}")
    wlog(f"  每卡显存占比   : {args.gpu_util}")
    wlog(f"  日志目录       : {LOG_DIR}")
    wlog("=" * 60)

    vllm_proc  = None
    agent_proc = None
    vllm_log   = None
    agent_log  = None

    vllm_restarts  = 0
    agent_restarts = 0

    def shutdown(signum, frame):
        wlog("收到终止信号，正在关闭...", "INFO")
        kill_proc(agent_proc, "DSL-Agent")
        kill_proc(vllm_proc,  "vLLM")
        wdog_log.close()
        sys.exit(0)

    signal.signal(signal.SIGINT,  shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    # ── 阶段 1：启动 vLLM ─────────────────────────────────────────────────
    if args.skip_vllm:
        wlog("--skip-vllm: 跳过 vLLM 启动，直接等待服务就绪...")
        if not wait_for_vllm(args.vllm_port):
            wlog("vLLM 服务不可达，退出", "ERROR")
            sys.exit(1)
    else:
        if vllm_is_ready(args.vllm_port):
            wlog(f"vLLM 已在 port={args.vllm_port} 运行，跳过启动")
        else:
            vllm_log, vllm_log_path = open_log_file("vllm")
            wlog(f"vLLM 日志: {vllm_log_path}")
            vllm_proc = start_vllm(
                args.vllm_port, args.vllm_gpus, args.gpu_util, args.model_path, args.vllm_bin,
                args.max_model_len, args.vllm_args, vllm_log
            )
            if not wait_for_vllm(args.vllm_port):
                wlog("vLLM 启动失败（超时），退出", "ERROR")
                kill_proc(vllm_proc, "vLLM")
                sys.exit(1)

    # ── 阶段 2：启动 Agent ────────────────────────────────────────────────
    agent_log, agent_log_path = open_log_file("agent")
    wlog(f"Agent 日志: {agent_log_path}")
    agent_proc = start_agent(args.vllm_port, args.train_gpu, args.agent_args, agent_log)

    # ── 阶段 3：监控循环 ──────────────────────────────────────────────────
    vllm_delay  = RESTART_BASE_DELAY
    agent_delay = RESTART_BASE_DELAY

    while True:
        time.sleep(MONITOR_INTERVAL)

        # ── 检查 vLLM ────────────────────────────────────────────────────
        if not args.skip_vllm and vllm_proc is not None:
            rc = vllm_proc.poll()
            if rc is not None:
                vllm_restarts += 1
                wlog(f"vLLM 进程退出（rc={rc}），第 {vllm_restarts} 次重启，"
                     f"等待 {vllm_delay}s...", "WARN")

                # 先暂停 agent，等 vLLM 重启好了再恢复
                kill_proc(agent_proc, "DSL-Agent")
                agent_proc = None

                time.sleep(vllm_delay)
                vllm_delay = min(vllm_delay * 2, RESTART_MAX_DELAY)

                if vllm_log:
                    vllm_log.close()
                vllm_log, vllm_log_path = open_log_file("vllm")
                wlog(f"vLLM 重启日志: {vllm_log_path}")
                vllm_proc = start_vllm(
                    args.vllm_port, args.vllm_gpus, args.gpu_util, args.model_path, args.vllm_bin,
                    args.max_model_len, args.vllm_args, vllm_log
                )
                if not wait_for_vllm(args.vllm_port):
                    wlog("vLLM 重启失败，继续等待下一轮...", "WARN")
                    continue
                vllm_delay = RESTART_BASE_DELAY   # 重置退避
            else:
                # vLLM 在跑：额外做一次 HTTP 健康检查（防僵死）
                if not vllm_is_ready(args.vllm_port):
                    wlog("vLLM 进程存在但 HTTP 不可达（可能僵死），强制重启", "WARN")
                    kill_proc(vllm_proc, "vLLM")
                    vllm_proc = None
                    continue

        # ── 检查 Agent ────────────────────────────────────────────────────
        if agent_proc is not None:
            rc = agent_proc.poll()
            if rc is not None:
                if rc == 0:
                    wlog("DSL-Agent 正常退出（rc=0），watchdog 结束")
                    kill_proc(vllm_proc, "vLLM")
                    break

                agent_restarts += 1
                wlog(f"DSL-Agent 异常退出（rc={rc}），第 {agent_restarts} 次重启，"
                     f"等待 {agent_delay}s...", "WARN")
                time.sleep(agent_delay)
                agent_delay = min(agent_delay * 2, RESTART_MAX_DELAY)

                # 确认 vLLM 还好
                if not args.skip_vllm and not vllm_is_ready(args.vllm_port):
                    wlog("重启 agent 前 vLLM 不可达，先等待 vLLM...", "WARN")
                    if not wait_for_vllm(args.vllm_port):
                        continue

                if agent_log:
                    agent_log.close()
                agent_log, agent_log_path = open_log_file("agent")
                wlog(f"Agent 重启日志: {agent_log_path}")
                agent_proc = start_agent(args.vllm_port, args.train_gpu,
                                         args.agent_args, agent_log)
                agent_delay = RESTART_BASE_DELAY   # 重置退避
        else:
            # agent 为 None（vLLM 重启后等待重新拉起）
            if vllm_is_ready(args.vllm_port):
                wlog("vLLM 就绪，重新启动 DSL-Agent")
                if agent_log:
                    agent_log.close()
                agent_log, agent_log_path = open_log_file("agent")
                wlog(f"Agent 重启日志: {agent_log_path}")
                agent_proc = start_agent(args.vllm_port, args.train_gpu,
                                         args.agent_args, agent_log)

        # 状态心跳（每分钟打印一次）
        if int(time.time()) % 60 < MONITOR_INTERVAL:
            vllm_status  = "running" if (vllm_proc  and vllm_proc.poll()  is None) else "stopped"
            agent_status = "running" if (agent_proc and agent_proc.poll() is None) else "stopped"
            wlog(f"心跳 | vLLM={vllm_status} (重启{vllm_restarts}次) | "
                 f"Agent={agent_status} (重启{agent_restarts}次)")

    wdog_log.close()


if __name__ == "__main__":
    main()
