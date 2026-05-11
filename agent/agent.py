"""
autoresearch AI agent
- 调用本地 vLLM 服务（Qwen3-Coder-30B-A3B-Instruct）生成实验方案
- 在 GPU 0 上运行 train.py（5分钟预算）
- 自动 keep/discard，循环运行
"""

import os
import re
import sys
import time
import subprocess
import traceback

from openai import OpenAI

# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
WORK_DIR  = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if WORK_DIR not in sys.path:
    sys.path.insert(0, WORK_DIR)

from runtime.repo_paths import DEFAULT_SERVED_MODEL_NAME

MODEL     = DEFAULT_SERVED_MODEL_NAME
VLLM_URL  = os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1")
TRAIN_GPU = os.environ.get("TRAIN_GPU", "0")
TSV_PATH  = os.path.join(WORK_DIR, "results.tsv")
LOG_PATH  = os.path.join(WORK_DIR, "run.log")
LOGS_DIR  = os.path.join(WORK_DIR, "agent", "run_logs")  # 每次实验的独立日志目录

# A100 baseline（已通过实验验证）
A100_BASELINE_BPB = 1.110137
A100_BASELINE_MEM = 43.9

# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

def read_file(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def write_file(path, content):
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def run_cmd(cmd, cwd=None, timeout=None, env=None, capture=True):
    cwd = cwd or WORK_DIR
    result = subprocess.run(
        cmd, shell=True, text=True, cwd=cwd,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.STDOUT if capture else None,
        timeout=timeout, env=env,
    )
    return (result.stdout or "").strip()


def get_best_bpb():
    """从 results.tsv 中读取最低的 keep 状态 val_bpb。"""
    if not os.path.exists(TSV_PATH):
        return A100_BASELINE_BPB
    best = A100_BASELINE_BPB
    with open(TSV_PATH) as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 4 and parts[3] == "keep":
                try:
                    bpb = float(parts[1])
                    if 0 < bpb < best:
                        best = bpb
                except ValueError:
                    pass
    return best


def init_results_tsv():
    """初始化 results.tsv，记录 A100 基线。"""
    os.makedirs(LOGS_DIR, exist_ok=True)
    if os.path.exists(TSV_PATH):
        # 如果是旧格式（没有新列），追加列头注释即可，不覆盖
        with open(TSV_PATH, "r") as f:
            header = f.readline()
        if "num_steps" not in header:
            # 旧文件：重命名备份，新建带完整列的文件，把旧数据追加进去
            import shutil
            shutil.copy(TSV_PATH, TSV_PATH + ".bak")
            old_lines = open(TSV_PATH).readlines()[1:]  # 跳过旧 header
            with open(TSV_PATH, "w") as f:
                f.write("commit\tval_bpb\tmemory_gb\tstatus\t"
                        "num_steps\ttotal_tokens_M\tmfu_percent\t"
                        "flops_per_token\tnum_params_M\tdepth\t"
                        "training_sec\tdescription\n")
                for line in old_lines:
                    parts = line.rstrip("\n").split("\t")
                    # 旧格式只有 5 列，补齐新列为空
                    while len(parts) < 5:
                        parts.append("")
                    commit, bpb, mem, status, desc = parts[:5]
                    f.write(f"{commit}\t{bpb}\t{mem}\t{status}\t"
                            f"\t\t\t\t\t\t\t{desc}\n")
            print("[Agent] results.tsv 升级到新格式（旧数据已备份至 results.tsv.bak）")
        return

    baseline_commit = run_cmd("git rev-parse --short HEAD")
    with open(TSV_PATH, "w") as f:
        f.write("commit\tval_bpb\tmemory_gb\tstatus\t"
                "num_steps\ttotal_tokens_M\tmfu_percent\t"
                "flops_per_token\tnum_params_M\tdepth\t"
                "training_sec\tdescription\n")
        f.write(f"{baseline_commit}\t{A100_BASELINE_BPB:.6f}\t{A100_BASELINE_MEM}\tkeep\t"
                f"370\t195.0\t\t\t\t8\t300\tA100 baseline (verified)\n")
    print(f"[Agent] 初始化 results.tsv，A100 基线 val_bpb={A100_BASELINE_BPB}")


def append_result(commit_hash, val_bpb, memory_gb, status, description, extra=None):
    desc = description.replace("\t", " ")[:100]
    e = extra or {}
    with open(TSV_PATH, "a") as f:
        f.write(
            f"{commit_hash}\t{val_bpb:.6f}\t{memory_gb:.1f}\t{status}\t"
            f"{e.get('num_steps', '')}\t{e.get('total_tokens_M', '')}\t"
            f"{e.get('mfu_percent', '')}\t{e.get('flops_per_token', '')}\t"
            f"{e.get('num_params_M', '')}\t{e.get('depth', '')}\t"
            f"{e.get('training_sec', '')}\t{desc}\n"
        )


def extract_python_block(text):
    """从 LLM 回复中提取 ```python ... ``` 块。"""
    # 优先匹配 ```python
    m = re.search(r"```python\s*\n(.*?)```", text, re.DOTALL)
    if m:
        return m.group(1)
    # 兜底：匹配第一个 ``` 块
    m = re.search(r"```\s*\n(.*?)```", text, re.DOTALL)
    if m:
        return m.group(1)
    return None


def extract_commit_msg(text):
    m = re.search(r"COMMIT:\s*(.+)", text)
    if m:
        return m.group(1).strip()[:120]
    # 尝试从 reasoning 里提取
    m = re.search(r"<reasoning>.*?try\s+(.+?)[\n<]", text, re.DOTALL | re.IGNORECASE)
    if m:
        return f"experiment: {m.group(1).strip()[:80]}"
    return "experiment: auto-generated change"

# ---------------------------------------------------------------------------
# LLM 调用
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are an autonomous AI researcher running the autoresearch experiment loop.
Your goal: modify train.py to achieve the lowest possible val_bpb (bits per byte).

## Platform
- GPU: NVIDIA A100-SXM4-80GB (Ampere, sm_80 — NOT Hopper)
- Flash Attention 3 via kernels-community (Ampere-compatible)
- 5-minute training budget per experiment
- A100 baseline val_bpb: ~1.110 (H100 baseline in README is 0.9979 — ignore that)
- A100 achieves ~195M tokens/run, ~370 steps at current batch size

## Rules
- You may only modify train.py
- Do NOT modify prepare.py (read-only evaluation harness)
- Do NOT add new pip packages
- Code must run without crashing and finish within 5 minutes
- Simplicity criterion: prefer simpler code if improvement is small
- If VRAM blows up dramatically, that's bad even if val_bpb improves

## Output format
1. Write <reasoning>...</reasoning> explaining your idea (be specific about what you're changing and why)
2. Output the COMPLETE new train.py wrapped in ```python ... ```
3. Write a commit message: COMMIT: <short message>

Be creative. Try different things: learning rate schedules, architectural changes,
optimizer tuning, batch size, model dimensions, attention patterns, etc.
Analyze the history of experiments to avoid repeating failed attempts.
"""

def trim_results_tsv(tsv_text, max_lines=20):
    """只保留 header + 最近 max_lines 行实验记录。"""
    lines = tsv_text.strip().splitlines()
    if len(lines) <= max_lines + 1:
        return tsv_text
    return "\n".join(lines[:1] + lines[-(max_lines):])


def call_llm(client, ctx, experiment_num):
    """调用 LLM 生成新的 train.py。"""
    # 裁剪历史，避免 token 超限
    results_section = trim_results_tsv(ctx["results_tsv"]) if ctx["results_tsv"] else "（尚无实验记录）"
    git_log = "\n".join(ctx["git_log"].splitlines()[:8])   # 只保留最近 8 条

    user_msg = f"""\
## Current experiment: #{experiment_num}

## Experiment history (results.tsv)
{results_section}

## Git log (recent)
{git_log}

## Current train.py
```python
{ctx["train_py"]}
```

Now propose your next experiment. Remember:
- Analyze the history — what worked, what didn't
- Make ONE clear hypothesis and change
- Output complete train.py and commit message
"""

    print(f"[Agent] 调用 LLM（实验 #{experiment_num}）...")
    t0 = time.time()

    # 模型上下文 32768 tokens；输入约 8000，输出留 16000（足够输出完整 train.py）
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_msg},
        ],
        max_tokens=16000,
        temperature=0.7,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    
    elapsed = time.time() - t0
    text = response.choices[0].message.content
    print(f"[Agent] LLM 回复完成，耗时 {elapsed:.1f}s，{len(text)} 字符")
    return text


# ---------------------------------------------------------------------------
# 实验循环
# ---------------------------------------------------------------------------

def run_training(experiment_num, commit_hash):
    """在 GPU 0 上运行 train.py，返回日志内容，并保存独立日志文件。"""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = TRAIN_GPU
    env["HF_ENDPOINT"] = "https://hf-mirror.com"
    env["HF_HUB_OFFLINE"] = "1"          # 使用本地缓存的 flash-attn3 kernel
    for k in ["http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"]:
        env.pop(k, None)

    print(f"[Agent] 开始训练（GPU {TRAIN_GPU}，最多 700s）...")
    t0 = time.time()
    try:
        result = subprocess.run(
            "uv run train.py",
            shell=True, text=True, cwd=WORK_DIR,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            timeout=700, env=env,
        )
        log = result.stdout or ""
    except subprocess.TimeoutExpired:
        log = "TIMEOUT: experiment exceeded 700 seconds\n"

    elapsed = time.time() - t0
    print(f"[Agent] 训练结束，耗时 {elapsed:.0f}s")

    # 保存到共享 run.log（最新一次）
    write_file(LOG_PATH, log)

    # 同时保存到独立日志（不会被覆盖）
    os.makedirs(LOGS_DIR, exist_ok=True)
    import datetime
    ts = datetime.datetime.now().strftime("%m%d_%H%M%S")
    per_run_log = os.path.join(LOGS_DIR, f"exp{experiment_num:04d}_{ts}_{commit_hash}.log")
    write_file(per_run_log, log)

    return log


def parse_results(log):
    """从训练日志中解析所有汇总指标。"""
    def _float(pattern):
        m = re.search(pattern, log, re.MULTILINE)
        return float(m.group(1)) if m else None

    bpb         = _float(r"^val_bpb:\s+(\S+)")
    vram_mb     = _float(r"^peak_vram_mb:\s+(\S+)")
    num_steps   = _float(r"^num_steps:\s+(\S+)")
    tokens_m    = _float(r"^total_tokens_M:\s+(\S+)")
    mfu         = _float(r"^mfu_percent:\s+(\S+)")
    params_m    = _float(r"^num_params_M:\s+(\S+)")
    depth       = _float(r"^depth:\s+(\S+)")
    train_sec   = _float(r"^training_seconds:\s+(\S+)")
    # FLOPs per token 在日志开头
    flops       = _float(r"Estimated FLOPs per token:\s+(\S+)")

    if bpb is None:
        return 0.0, 0.0, True, {}   # crash

    memory_gb = round((vram_mb or 0) / 1024, 1)
    extra = {
        "num_steps":      int(num_steps)   if num_steps  else "",
        "total_tokens_M": round(tokens_m, 1) if tokens_m else "",
        "mfu_percent":    round(mfu, 2)    if mfu        else "",
        "flops_per_token": f"{flops:.3e}"  if flops      else "",
        "num_params_M":   round(params_m, 1) if params_m else "",
        "depth":          int(depth)       if depth      else "",
        "training_sec":   round(train_sec) if train_sec  else "",
    }
    return bpb, memory_gb, False, extra


def git_setup():
    """创建/切换到 autoresearch 分支。"""
    import datetime
    today = datetime.date.today().strftime("mar%d")
    
    current = run_cmd("git branch --show-current")
    if current.startswith("autoresearch/"):
        print(f"[Agent] 已在分支: {current}")
        return
    
    branch = f"autoresearch/{today}"
    existing = run_cmd("git branch")
    if branch in existing:
        run_cmd(f"git checkout {branch}")
    else:
        run_cmd(f"git checkout -b {branch}")
    print(f"[Agent] 分支: {branch}")


def main():
    print("=" * 70)
    print("[Agent] autoresearch AI agent 启动")
    print(f"[Agent] 工作目录: {WORK_DIR}")
    print(f"[Agent] vLLM URL: {VLLM_URL}")
    print(f"[Agent] 训练 GPU: {TRAIN_GPU}")
    print("=" * 70)

    # OpenAI 客户端（指向本地 vLLM）
    client = OpenAI(base_url=VLLM_URL, api_key="not-needed")

    # Git 分支
    git_setup()

    # 初始化 results.tsv
    init_results_tsv()

    experiment_num = 0

    while True:
        experiment_num += 1
        print(f"\n{'='*70}")
        print(f"[Agent] ===== 实验 #{experiment_num} =====")
        print(f"{'='*70}")

        try:
            # 读取当前状态
            ctx = {
                "train_py":    read_file(os.path.join(WORK_DIR, "train.py")),
                "results_tsv": read_file(TSV_PATH) if os.path.exists(TSV_PATH) else "",
                "git_log":     run_cmd("git log --oneline -15"),
            }

            # 记录 pre-experiment 状态
            pre_commit = run_cmd("git rev-parse --short HEAD")

            # 调用 LLM
            llm_response = call_llm(client, ctx, experiment_num)

            # 保存 LLM 原始输出供调试
            with open(os.path.join(WORK_DIR, "agent", "llm_raw_output.txt"), "w") as f:
                f.write(llm_response)

            # 提取新 train.py
            new_train = extract_python_block(llm_response)
            if not new_train:
                print("[Agent] 警告：无法从 LLM 回复中提取 train.py，跳过本轮")
                time.sleep(10)
                continue

            commit_msg = extract_commit_msg(llm_response)
            print(f"[Agent] 提交信息: {commit_msg}")

            # 应用修改
            write_file(os.path.join(WORK_DIR, "train.py"), new_train)

            # git commit
            run_cmd("git add train.py")
            run_cmd(f'git commit -m "{commit_msg}"')
            new_commit = run_cmd("git rev-parse --short HEAD")
            print(f"[Agent] Git commit: {new_commit}")

            # 运行训练
            log = run_training(experiment_num, new_commit)

            # 解析结果
            val_bpb, memory_gb, is_crash, extra = parse_results(log)

            if is_crash:
                print("[Agent] ❌ 训练崩溃！最后 30 行日志：")
                print("\n".join(log.split("\n")[-30:]))
                append_result(new_commit, 0.0, 0.0, "crash", commit_msg)
                run_cmd(f"git reset --hard {pre_commit}")
                print(f"[Agent] 已回滚到 {pre_commit}")
            else:
                best_bpb = get_best_bpb()
                if val_bpb < best_bpb:
                    status = "keep"
                    print(f"[Agent] ✅ 改进！val_bpb {val_bpb:.6f} < {best_bpb:.6f} → KEEP")
                else:
                    status = "discard"
                    print(f"[Agent] ⬇ 无改进：val_bpb {val_bpb:.6f} >= {best_bpb:.6f} → DISCARD")
                    run_cmd(f"git reset --hard {pre_commit}")
                    print(f"[Agent] 已回滚到 {pre_commit}")

                append_result(new_commit, val_bpb, memory_gb, status, commit_msg, extra)
                print(f"[Agent] 记录结果: val_bpb={val_bpb:.6f}  "
                      f"steps={extra.get('num_steps','')}  "
                      f"tokens={extra.get('total_tokens_M','')}M  "
                      f"mfu={extra.get('mfu_percent','')}%  "
                      f"mem={memory_gb}GB  [{status}]")

        except KeyboardInterrupt:
            print("\n[Agent] 收到 Ctrl+C，退出")
            sys.exit(0)
        except Exception as e:
            print(f"[Agent] 循环异常: {e}")
            traceback.print_exc()
            print("[Agent] 等待 30s 后重试...")
            time.sleep(30)


if __name__ == "__main__":
    main()
