"""
DSL Optimizer Agent for autoresearch
=====================================
替代原 agent.py 的 "修改整个 train.py" 策略。
本 agent 让 LLM 使用 DSL 设计优化器更新公式和超参，然后编译、注入训练。

流程：
  1. LLM 读取历史实验记录，提出新的 DSL 优化器方案
  2. 编译 DSL → PyTorch 优化器代码（via DSL_compiler.py）
  3. 冒烟测试（可选）
  4. 写入 current_dsl_opt.py + current_dsl_config.py
  5. 运行 train_dsl.py（5 分钟预算）
  6. 解析结果，写入 experiments/{timestamp}_exp{N:04d}/
  7. 更新全局 dsl_results.tsv，循环

用法:
    cd autoresearch
    uv run agent/dsl_agent.py [--max_experiments N] [--smoke_steps 20]
"""

import os
import re
import sys
import json
import time
import datetime
import subprocess
import traceback
import argparse
import textwrap

from openai import OpenAI

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

WORK_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if WORK_DIR not in sys.path:
    sys.path.insert(0, WORK_DIR)

from runtime.repo_paths import DEFAULT_SERVED_MODEL_NAME, DSL_COMPILER_DIR, ensure_sys_path

EXPERIMENTS_DIR  = os.path.join(WORK_DIR, "experiments")
TSV_PATH         = os.path.join(EXPERIMENTS_DIR, "dsl_results.tsv")
LOGS_DIR         = os.path.join(EXPERIMENTS_DIR, "logs")
CUR_OPT_PATH     = os.path.join(WORK_DIR, "current_dsl_opt.py")
CUR_CFG_PATH     = os.path.join(WORK_DIR, "current_dsl_config.py")

# LLM / GPU config
MODEL     = DEFAULT_SERVED_MODEL_NAME
VLLM_URL  = os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1")
TRAIN_GPU = os.environ.get("TRAIN_GPU", "0")

# Add DSL compiler to path
ensure_sys_path(DSL_COMPILER_DIR)

# ---------------------------------------------------------------------------
# Results tracking
# ---------------------------------------------------------------------------

TSV_HEADER = ("timestamp\texp_id\tdsl_name\tval_bpb\tmemory_gb\tstatus\t"
              "num_steps\ttotal_tokens_M\tmfu_percent\ttraining_sec\tdescription\n")


def init_tsv():
    os.makedirs(EXPERIMENTS_DIR, exist_ok=True)
    os.makedirs(LOGS_DIR, exist_ok=True)
    if not os.path.exists(TSV_PATH):
        with open(TSV_PATH, "w") as f:
            f.write(TSV_HEADER)
        print(f"[DSL-Agent] 初始化 {TSV_PATH}")


def append_result(ts, exp_id, dsl_name, val_bpb, memory_gb, status, description, extra=None):
    e = extra or {}
    desc = description.replace("\t", " ")[:120]
    with open(TSV_PATH, "a") as f:
        f.write(
            f"{ts}\t{exp_id:04d}\t{dsl_name}\t{val_bpb:.6f}\t{memory_gb:.1f}\t{status}\t"
            f"{e.get('num_steps','')}\t{e.get('total_tokens_M','')}\t"
            f"{e.get('mfu_percent','')}\t{e.get('training_sec','')}\t{desc}\n"
        )


def get_best_bpb():
    """返回历史最低的 keep 状态 val_bpb；无记录则返回 inf。"""
    if not os.path.exists(TSV_PATH):
        return float("inf")
    best = float("inf")
    with open(TSV_PATH) as f:
        for line in f:
            if line.startswith("timestamp"):
                continue
            parts = line.strip().split("\t")
            if len(parts) >= 6 and parts[5] == "keep":
                try:
                    bpb = float(parts[3])
                    if 0 < bpb < best:
                        best = bpb
                except ValueError:
                    pass
    return best


def read_tsv_recent(max_rows=25):
    if not os.path.exists(TSV_PATH):
        return "(no experiments yet)"
    lines = open(TSV_PATH).readlines()
    if len(lines) <= max_rows + 1:
        return "".join(lines)
    return "".join(lines[:1] + lines[-(max_rows):])

# ---------------------------------------------------------------------------
# DSL compilation
# ---------------------------------------------------------------------------

def compile_dsl(dsl_text: str, class_name: str = "CompiledOptimizer"):
    """
    Compile DSL → (ok, python_code, hparam_dict, errors).
    """
    from DSL_compiler import compile_dsl_to_torch
    defaults = dict(lr=3e-4, beta1=0.9, beta2=0.999, eps=1e-8, wd=0.0,
                    gamma=0.01, ns_steps=5)
    result = compile_dsl_to_torch(dsl_text, class_name=class_name,
                                  kind_hint="Any", defaults=defaults)
    return result.ok, result.python_code, (result.hparams or {}), result.errors


def smoke_test_dsl(py_code: str, n_steps: int = 20) -> tuple:
    """在极小模型上冒烟测试编译后的优化器。"""
    import torch
    import torch.nn as nn
    ns = {}
    exec(py_code.replace("CompiledOptimizer", "_SmokeOpt"), ns)
    SmokeOpt = ns["_SmokeOpt"]

    class _Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(16, 32)
            self.fc2 = nn.Linear(32, 8)
        def forward(self, x):
            return self.fc2(torch.relu(self.fc1(x)))

    model = _Tiny()
    param_list = [p for p in model.parameters() if p.ndim >= 2]
    opt = SmokeOpt(param_list, lr=1e-3)
    p0 = param_list[0].data.clone()
    for _ in range(n_steps):
        x = torch.randn(4, 16)
        loss = model(x).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    changed = not torch.allclose(param_list[0].data, p0)
    if not torch.isfinite(loss):
        return False, f"loss non-finite: {loss.item()}"
    if not changed:
        return False, "params unchanged after step"
    return True, f"OK (loss={loss.item():.4f})"


# ---------------------------------------------------------------------------
# Experiment record
# ---------------------------------------------------------------------------

def save_experiment(exp_dir: str, dsl_text: str, py_code: str, hparams: dict,
                    result: dict, log: str):
    """保存单次实验的所有产物到 experiments/{ts}_exp{N}/ 目录。"""
    os.makedirs(exp_dir, exist_ok=True)

    with open(os.path.join(exp_dir, "optimizer.dsl"), "w") as f:
        f.write(dsl_text)

    with open(os.path.join(exp_dir, "optimizer.py"), "w") as f:
        f.write(py_code)

    with open(os.path.join(exp_dir, "hparams.json"), "w") as f:
        json.dump(hparams, f, indent=2)

    with open(os.path.join(exp_dir, "result.json"), "w") as f:
        json.dump(result, f, indent=2)

    with open(os.path.join(exp_dir, "train.log"), "w") as f:
        f.write(log)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def run_training(exp_dir: str, exp_id: int, ts: str) -> str:
    """运行 train_dsl.py，返回标准输出日志。"""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = TRAIN_GPU
    env["HF_ENDPOINT"]      = "https://hf-mirror.com"
    env["HF_HUB_OFFLINE"]   = "1"
    # Reduce allocator fragmentation from repeated torch.compile DSL optimizer changes
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    for k in ["http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"]:
        env.pop(k, None)

    print(f"[DSL-Agent] 开始训练（GPU {TRAIN_GPU}，最多 700s）...")
    t0 = time.time()
    try:
        result = subprocess.run(
            "uv run train_dsl.py",
            shell=True, text=True, cwd=WORK_DIR,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            timeout=700, env=env,
        )
        log = result.stdout or ""
    except subprocess.TimeoutExpired:
        log = "TIMEOUT: experiment exceeded 700 seconds\n"

    elapsed = time.time() - t0
    print(f"[DSL-Agent] 训练结束，耗时 {elapsed:.0f}s")
    return log


def parse_results(log: str) -> tuple:
    """解析训练日志 → (val_bpb, memory_gb, is_crash, extra_dict)。"""
    def _float(pattern):
        m = re.search(pattern, log, re.MULTILINE)
        return float(m.group(1)) if m else None

    bpb      = _float(r"^val_bpb:\s+(\S+)")
    vram_mb  = _float(r"^peak_vram_mb:\s+(\S+)")
    steps    = _float(r"^num_steps:\s+(\S+)")
    tokens_m = _float(r"^total_tokens_M:\s+(\S+)")
    mfu      = _float(r"^mfu_percent:\s+(\S+)")
    params_m = _float(r"^num_params_M:\s+(\S+)")
    depth    = _float(r"^depth:\s+(\S+)")
    train_s  = _float(r"^training_seconds:\s+(\S+)")
    dsl_name_m = re.search(r"^dsl_name:\s+(\S+)", log, re.MULTILINE)
    dsl_name = dsl_name_m.group(1) if dsl_name_m else "unknown"

    if bpb is None:
        return 0.0, 0.0, True, {}, dsl_name

    memory_gb = round((vram_mb or 0) / 1024, 1)
    extra = {
        "num_steps":      int(steps)       if steps    else "",
        "total_tokens_M": round(tokens_m, 1) if tokens_m else "",
        "mfu_percent":    round(mfu, 2)    if mfu      else "",
        "num_params_M":   round(params_m, 1) if params_m else "",
        "depth":          int(depth)       if depth    else "",
        "training_sec":   round(train_s)   if train_s  else "",
    }
    return bpb, memory_gb, False, extra, dsl_name


# ---------------------------------------------------------------------------
# LLM
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are an optimizer design agent for transformer language model pretraining.

## Your task
Design a novel optimizer UPDATE RULE using the DSL below to minimize val_bpb
(bits per byte — lower is better).

## Context
- Model: ~30M param GPT, 7 transformer layers, 12 heads, n_embd=384
- Your optimizer controls ONLY the 2D MATRIX parameters inside transformer blocks
  (Q, K, V, out projections, MLP weights — everything in transformer.h)
- Embeddings, lm_head, and per-layer scalars use fixed AdamW (not your job)
- Training budget: 5 minutes (TIME_BUDGET = 300s)
- Platform: NVIDIA A100 SXM4 80GB (Ampere)

## DSL Quick Reference

--- Gradient-shaped states (same shape as parameter) ---
  state m  = beta1 * m  + (1 - beta1) * grad          # first moment (EMA)
  state v  = beta2 * v  + (1 - beta2) * square(grad)  # second moment
  state h  = beta2 * h  + (1 - beta2) * square(grad)  # curvature estimate
  state gp = gp                                         # previous gradient
  gp = grad                                             # update prev gradient

--- Matrix states [meta kind = Mat2D only] ---
  state_mat  L = beta2 * L + (1 - beta2) * (grad @ T(grad))   # left  factor
  state_rmat R = beta2 * R + (1 - beta2) * (T(grad) @ grad)   # right factor
  state_row  s = beta2 * s + (1 - beta2) * row_mean(square(grad))  # (rows, 1)
  state_col  c = beta2 * c + (1 - beta2) * col_mean(square(grad))  # (1, cols)
  state_block sb[tile, tile] = 0.9 * sb + 0.1 * block_rms(grad, tile, tile)  # compressed block grid

--- Scalar states ---
  state_scalar gain = 0.9 * gain + 0.1 * rms(grad)
  global_state_scalar g = 0.9 * g + 0.1 * global_gnorm

--- Classic direction ops ---
  grad                          sign(m)
  sigmoid(x)                    # logistic squashing; useful for Magma damping scores
  m / (sqrt(v) + eps)           # Adam adaptive
  m / clip(h, gamma)            # Sophia curvature clipping (RECOMMENDED — works well)
  normalize(m)                  # unit-vector direction
  nesterov(m, grad, beta1)      # lookahead direction from EMA buffer + current grad
  row_norm(m)                   # row-wise normalized [Mat2D]
  cossim(x, y)                  # cosine similarity over whole tensor -> Scalar

--- Extended scaling (NEW) ---
  softsign(m)                   # m / (1 + |m|)  — bounded, smooth alternative to sign
  rsqrt(v)                      # 1 / sqrt(v + eps)  — inverse sqrt scaling
  atan2(m, sqrt(v))             # phase angle in (m, sqrt(v)) space
  clip(x, gamma)                # symmetric clamp: clamp(-|gamma|, |gamma|)  ← Sophia style
  clip(x, lo, hi)               # asymmetric clamp: clamp(lo, hi)  ← e.g. clip(snr, 0.1, 10.0)
  clamp(x, lo, hi)              # alias for clip(x, lo, hi)
  tmp = ...                     # bare assignment creates a temporary intermediate

--- Higher-order approximations (NEW) ---
  grad_snr(m, v, eps)           # signal-to-noise ratio: |m| / (sqrt(v - m²) + eps)
  fisher_diag(v, eps)           # approx Fisher diagonal: 1 / (v + eps)
  sign_agree(m, grad)           # 1 where sign(m)==sign(grad), 0 otherwise
  ema_debias(x, beta, step)     # explicit bias correction: x / (1 - beta^step)

--- Conditional branching (NEW — enables warmup, adaptive logic) ---
  where(cond, a, b)             # select a if cond else b (scalar or tensor)
  step < warmup                 # comparison: True for first `warmup` steps
  global_gnorm > 1.0            # compare against pre-computed global grad norm

--- Built-in scalars (NEW) ---
  step          # current optimizer step (int, starts from 1)
  warmup        # warmup length (declare with hparam warmup = 200)
  global_gnorm  # L2 norm of ALL gradients across all params this step
  p_rows        # parameter shape: rows  (useful for layer-adaptive scaling)
  p_cols        # parameter shape: cols
  p_ndim        # parameter number of dimensions
  p_numel       # parameter total elements

--- Backend semantics controls (compile-time meta flags) ---
  meta bias_correction = false   # disable backend EMA debias injection
  meta decoupled_wd = false      # disable backend decoupled weight decay injection
  meta sanitize_update = false   # disable backend nan/inf cleanup
  meta clip_update_rms = false   # disable backend RMS clipping
  meta max_update_rms = 0.5      # override backend RMS clip threshold
  meta mask_seed = 123           # reproducible RNG stream for block_mask
  meta block_mask_granularity = module   # block | module

--- State storage controls (compile-time meta flags) ---
  meta grad_state_dtype = float32      # param | float32 | bfloat16 | float16
  meta scalar_state_dtype = float32
  meta row_state_dtype = float32
  meta block_state_dtype = float32
  meta mat_left_state_dtype = float32
  meta grad_state_init = zeros         # zeros | ones | const
  meta scalar_state_init = 0.0
  meta global_scalar_state_init = 0.0
  meta block_state_init = zeros
  meta mat_left_state_init = eye       # eye | zeros | ones | const
  meta mat_state_scale = 1e-4

--- Preconditioning [Mat2D only] ---
  block_inv_sqrt(L) @ G @ block_inv_sqrt(R)   # Shampoo
  polar(G)                                     # Muon with Polar Express coefficients
  project_psd(L)                               # PSD projection for square states
  low_rank(G, rank)                            # truncated SVD low-rank approximation
  sketch(G, rank)                              # randomized low-rank sketch
  project_fro(G, tau)                          # Frobenius norm projection

--- Element-wise ---
  abs(x)  exp(x)  log(x)  tanh(x)  clip(x, gamma)  sqrt(x)  square(x)  relu(x)
  triu(x)  tril(x)  trace(x)

--- Dimension-wise reductions [Mat2D only] ---
  row_mean(x)  col_mean(x)      # keep singleton axis: (rows,1) / (1,cols)
  row_var(x)   col_var(x)
  row_rms(x)   col_rms(x)
  row_max(x)   col_max(x)
  row_min(x)   col_min(x)

--- Block / tiled ops [Mat2D only] ---
  block_mean(x, br, bc)         # broadcast block-wise means back to full matrix
  block_rms(x, br, bc)          # broadcast block-wise RMS back to full matrix
  block_max(x, br, bc)
  block_min(x, br, bc)
  block_cossim(x, y, br, bc)    # block-wise cosine similarity, broadcast back
  block_mask(ref, p, br, bc)    # Bernoulli mask; reproducible/module-granular via meta flags

--- Aggregate → Scalar ---
  norm(x)  rms(x)  max_val(x)

--- Hyperparameter declarations (REQUIRED) ---
  hparam lr     = 3e-4            # ALWAYS declare lr
  hparam beta1  = 0.9
  hparam beta2  = 0.99
  hparam gamma  = 1e-3            # curvature clip threshold for Sophia-style
  hparam warmup = 200             # steps for linear warmup (use with where+step)
  hparam wd     = 0.05

  IMPORTANT — choose lr to match optimizer scale:
    Adam/Sophia-style (m / sqrt(v) or m / clip(h))  : lr ≈ 1e-4 – 1e-3  ← BEST SO FAR
    Lion-style (sign)                                 : lr ≈ 1e-4 – 3e-4
    Normalized gradient (normalize / softsign)        : lr ≈ 1e-3 – 1e-2
    Muon-style (polar/sign)                           : lr ≈ 0.01 – 0.05  ← BEST BASELINE 1.0862

## Output format

1. Write <reasoning>...</reasoning> explaining your hypothesis
2. Write a DSL program in a ```dsl ... ``` block
3. Write a name line: NAME: <short_snake_case_name>
4. Write a commit line: COMMIT: <short description>

## Rules
- ALWAYS include hparam lr
- Use explicit EMA: state m = beta1 * m + (1 - beta1) * grad  (no EMA() call)
- state_mat / state_rmat / state_row / state_col / state_block require meta kind = Mat2D
- polar(), block_inv_sqrt(), row_mean(), col_mean(), row_var(), col_var(), row_rms(), col_rms(), row_max(), col_max(), row_min(), col_min() require Mat2D tensors
- block_mean(), block_rms(), block_max(), block_min(), block_cossim(), block_mask(), project_psd(), low_rank(), sketch(), project_fro(), triu(), tril(), trace() are available for structured Mat2D optimizers
- state_scalar is per-parameter; global_state_scalar is shared optimizer-wide; state_block stores one value per block and expands automatically when read
- `meta mask_seed = ...` makes `block_mask` reproducible; `meta block_mask_granularity = module` means one Bernoulli sample for the whole parameter matrix in this harness
- Use temporary assignments to build staged pipelines, e.g. local scaling -> global correction
- If you need paper-faithful semantics, disable backend defaults explicitly with the new meta flags
- Do NOT output Python code — only DSL
- Avoid exact Adam/AdamW/SGD clones (explore new territory)
- Focus on: better convergence speed, lower memory, or improved stability

## IMPORTANT: Current experiment findings & proven baselines

Classic baseline results (5-min training, same model & data):
- Muon  (polar(m), lr=0.02)  : val_bpb = **1.0862**  ← BEST KNOWN RESULT
- AdamW (m/sqrt(v), lr=3e-4) : val_bpb = 1.2572
- DSL best so far             : val_bpb = 1.2665  (sophia+gradient normalization)
- RMSProp (grad/sqrt(v))      : val_bpb = 1.3459
- Code baseline (SGD+mom)     : val_bpb = 1.3500
- Lion  (sign momentum)       : val_bpb = 1.4231
- Sophia (m/clip(h,γ))        : val_bpb = 1.4706  (with default lr=3e-4, may be lr-sensitive)
- SGD+momentum                : val_bpb = 1.6706

KEY INSIGHT: Muon (meta kind = Mat2D, update = polar(m)) achieves 1.0862 — 14% better
than the DSL best. The critical factor is lr=0.02 (100× larger than Adam).
polar() is fast on 2D matrix params and highly effective.

PREVIOUS NOTE ABOUT polar() WAS WRONG — early polar experiments failed because lr was
set to 3e-4 (Adam scale) instead of 0.02 (Muon scale). With correct lr, polar() is
the best direction.

STRONGLY RECOMMENDED exploration directions (roughly ranked by promise):
1. Muon variants (meta kind = Mat2D, polar-based, lr ≈ 0.01–0.05):
   - Pure Muon: polar(m) with Nesterov momentum
   - Muon + curvature: polar(m) / clip(h, gamma)
   - Muon + SNR gate: where(snr > threshold, polar(m), m/sqrt(v))
   - Muon + warmup: where(step < warmup, m, polar(m))
2. Magma / masking variants (meta kind = Mat2D, usually lr ≈ 1e-3 or higher):
   - Magma wrapper: state_block s[tile, tile] = 0.9 * s + 0.1 * sigmoid(block_cossim(m, grad, tile, tile) / tau); update = s * block_mask(base, p, tile, tile) * base
   - SkipUpdate wrapper: update = block_mask(base, p, tile, tile) * base / p
   - Reproducible masking: add `meta mask_seed = 123`
   - Module-level masking: add `meta block_mask_granularity = module`
   - Adaptive base directions: base = grad/sqrt(v), m/sqrt(v), polar(m), or block-preconditioned directions
3. AdamW variants (lr ≈ 3e-4–1e-3):
   - Adam + gradient normalization (normalize(m) / sqrt(v))
   - Adam + SNR adaptive (current DSL best direction)
4. Hybrid Muon+Adam+Masking:
   - polar(m) * (1 - alpha) + m/sqrt(v) * alpha
   - Adaptive blend based on SNR or curvature
   - Mask the base update with momentum-gradient alignment or block-wise Bernoulli sampling

## CRITICAL DSL SYNTAX RULES (violations cause compile errors)

1. `update = <expr>` MUST BE THE VERY LAST LINE.
   The training loop automatically applies: param ← param - lr * update
   DO NOT write `param = param - update` or any `param = ...` after it.
   WRONG ❌:
     update = direction / clipped_h
     param = param - update          ← FORBIDDEN, causes compile error

   CORRECT ✓:
     update = direction / clipped_h   ← this is the final line, nothing after it

2. `update` is NOT a variable you can reference in other expressions.
   WRONG ❌:  result = update * 0.5
   CORRECT ✓: result = direction * 0.5 ; update = result

3. `param` is READ-ONLY inside expressions; you cannot assign to it.

4. The `update` expression is the raw update direction (not scaled by lr).
   The lr scaling is applied automatically. But you MAY embed lr explicitly:
     update = m / (sqrt(v) + eps)          ← lr applied by training loop
     update = lr * (m / (sqrt(v) + eps))   ← also valid, lr in DSL

## Working examples

### Classic Adam-style (minimal, works well):
```
hparam lr    = 3e-4
hparam beta1 = 0.9
hparam beta2 = 0.999
hparam eps   = 1e-8
state m = beta1 * m + (1 - beta1) * grad
state v = beta2 * v + (1 - beta2) * square(grad)
update = m / (sqrt(v) + eps)
```

### Sophia-style (BEST RESULT so far — val_bpb 1.321):
```
hparam lr    = 3e-4
hparam beta1 = 0.9
hparam beta2 = 0.99
hparam gamma = 1e-3
state m = beta1 * m + (1 - beta1) * grad
state h = beta2 * h + (1 - beta2) * square(grad)
update = m / clip(h, gamma)
```

### With warmup + global grad clipping (NEW capabilities):
```
hparam lr     = 3e-4
hparam beta1  = 0.9
hparam beta2  = 0.99
hparam gamma  = 1e-3
hparam eps    = 1e-8
hparam warmup = 200
state m = beta1 * m + (1 - beta1) * grad
state h = beta2 * h + (1 - beta2) * square(grad)
base_update    = m / clip(h, gamma)
warmup_scale   = where(step < warmup, step / (warmup + eps), 1.0)
gnorm_scale    = where(global_gnorm > 5.0, 5.0 / (global_gnorm + eps), 1.0)
update = base_update * warmup_scale * gnorm_scale
```

### SNR-gated Lion-style (NEW higher-order):
```
hparam lr    = 2e-4
hparam beta1 = 0.95
hparam beta2 = 0.99
hparam eps   = 1e-8
state m = beta1 * m + (1 - beta1) * grad
state v = beta2 * v + (1 - beta2) * square(grad)
snr    = grad_snr(m, v, eps)
gate   = where(snr > 1.0, 1.0, snr)
update = sign(m) * gate
```
"""


def call_llm(client, experiment_num: int, results_tsv: str,
             best_bpb: float, prev_dsls: list) -> str:
    """调用 LLM 生成新的 DSL 优化器方案。"""

    recent_experiments = ""
    if prev_dsls:
        entries = []
        for d in prev_dsls[-8:]:   # 最近 8 个
            bpb_val = d.get('val_bpb')
            bpb_str = f"{bpb_val:.4f}" if bpb_val is not None else "N/A"
            entries.append(
                f"Exp {d['exp_id']:04d} [{d['status']}] bpb={bpb_str}  "
                f"name={d['dsl_name']}  desc={d['description']}\n"
                f"  DSL:\n" + textwrap.indent(d['dsl_text'], "    ")
            )
        recent_experiments = "\n\n".join(entries)

    user_msg = f"""\
## Experiment #{experiment_num}

## Best val_bpb so far: {best_bpb:.6f}
(Lower is better. If no experiments yet, beat the simple momentum baseline ~1.35+)

## Recent experiment history (TSV)
{read_tsv_recent()}

## Recent DSL programs tried
{recent_experiments if recent_experiments else "(none yet)"}

Now design the next optimizer.
Analyze what worked and what didn't.
Make ONE clear hypothesis, then output the DSL.
"""

    print(f"[DSL-Agent] 调用 LLM（实验 #{experiment_num}）...")
    t0 = time.time()

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_msg},
        ],
        max_tokens=4096,
        temperature=0.7,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )

    elapsed = time.time() - t0
    text = response.choices[0].message.content
    print(f"[DSL-Agent] LLM 回复完成，耗时 {elapsed:.1f}s，{len(text)} 字符")
    return text


def extract_dsl(text: str):
    """从 LLM 回复提取 DSL 程序。"""
    m = re.search(r"```dsl\s*\n(.*?)```", text, re.DOTALL)
    if m:
        return m.group(1).strip()
    # 兜底：plain code block
    m = re.search(r"```\s*\n(hparam|meta|state|update).*?```", text, re.DOTALL)
    if m:
        return m.group(0).strip("` \n")
    return None


def extract_reasoning(text: str) -> str:
    m = re.search(r"<reasoning>(.*?)</reasoning>", text, re.DOTALL)
    return m.group(1).strip()[:500] if m else ""


def extract_name(text: str) -> str:
    m = re.search(r"NAME:\s*([A-Za-z0-9_]+)", text)
    return m.group(1).lower()[:40] if m else "dsl_opt"


def extract_commit(text: str) -> str:
    m = re.search(r"COMMIT:\s*(.+)", text)
    return m.group(1).strip()[:120] if m else "DSL optimizer experiment"


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="DSL Optimizer Agent")
    parser.add_argument("--max_experiments", type=int, default=0,
                        help="最多运行几个实验（0=无限）")
    parser.add_argument("--smoke_steps", type=int, default=30,
                        help="冒烟测试步数（0=跳过冒烟）")
    parser.add_argument("--skip_training", action="store_true",
                        help="只编译/冒烟，不实际训练（用于调试）")
    args = parser.parse_args()

    print("=" * 70)
    print("[DSL-Agent] DSL Optimizer Agent 启动")
    print(f"[DSL-Agent] 工作目录: {WORK_DIR}")
    print(f"[DSL-Agent] DSL 编译器: {DSL_COMPILER_DIR}")
    print(f"[DSL-Agent] vLLM URL: {VLLM_URL}")
    print(f"[DSL-Agent] 训练 GPU: {TRAIN_GPU}")
    print("=" * 70)

    client = OpenAI(base_url=VLLM_URL, api_key="not-needed")
    init_tsv()

    experiment_num = 0
    prev_dsls: list = []   # 历史 DSL 记录（供 LLM 参考）

    while True:
        if args.max_experiments > 0 and experiment_num >= args.max_experiments:
            print(f"[DSL-Agent] 已达到最大实验数 {args.max_experiments}，退出。")
            break

        experiment_num += 1
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        exp_dir = os.path.join(EXPERIMENTS_DIR, f"{ts}_exp{experiment_num:04d}")

        print(f"\n{'='*70}")
        print(f"[DSL-Agent] ===== 实验 #{experiment_num}  ({ts}) =====")
        print(f"{'='*70}")

        try:
            best_bpb = get_best_bpb()

            # ── 1. 调用 LLM 生成 DSL ───────────────────────────────────────
            llm_response = call_llm(client, experiment_num, read_tsv_recent(),
                                    best_bpb, prev_dsls)

            # 保存原始 LLM 输出供调试
            with open(os.path.join(WORK_DIR, "agent", "llm_raw_output.txt"), "w") as f:
                f.write(llm_response)

            dsl_text   = extract_dsl(llm_response)
            reasoning  = extract_reasoning(llm_response)
            dsl_name   = extract_name(llm_response)
            commit_msg = extract_commit(llm_response)

            if not dsl_text:
                print("[DSL-Agent] ⚠ 无法提取 DSL 程序，跳过本轮")
                time.sleep(10)
                continue

            print(f"[DSL-Agent] 名称: {dsl_name}")
            print(f"[DSL-Agent] 提交: {commit_msg}")
            print(f"[DSL-Agent] DSL:\n{textwrap.indent(dsl_text, '  ')}")

            # ── 2. 编译 DSL ────────────────────────────────────────────────
            ok, py_code, hparams, errors = compile_dsl(dsl_text, "CompiledOptimizer")
            if not ok:
                err_msg = "\n".join(errors)
                print(f"[DSL-Agent] ✗ 编译失败:\n{err_msg}")
                prev_dsls.append({
                    "exp_id": experiment_num, "ts": ts,
                    "dsl_name": dsl_name, "dsl_text": dsl_text,
                    "status": "compile_fail", "val_bpb": None,
                    "description": f"COMPILE FAIL: {err_msg[:80]}",
                })
                os.makedirs(exp_dir, exist_ok=True)
                with open(os.path.join(exp_dir, "optimizer.dsl"), "w") as f:
                    f.write(dsl_text)
                with open(os.path.join(exp_dir, "compile_error.txt"), "w") as f:
                    f.write(err_msg)
                append_result(ts, experiment_num, dsl_name, 0.0, 0.0, "compile_fail",
                              f"COMPILE FAIL: {err_msg[:80]}")
                continue

            print(f"[DSL-Agent] ✓ 编译成功  hparams: {hparams}")

            # ── 3. 冒烟测试 ────────────────────────────────────────────────
            if args.smoke_steps > 0:
                print(f"[DSL-Agent] 冒烟测试（{args.smoke_steps} 步）...")
                s_ok, s_msg = smoke_test_dsl(py_code, n_steps=args.smoke_steps)
                print(f"[DSL-Agent] {'✓' if s_ok else '✗'} 冒烟: {s_msg}")
                if not s_ok:
                    prev_dsls.append({
                        "exp_id": experiment_num, "ts": ts,
                        "dsl_name": dsl_name, "dsl_text": dsl_text,
                        "status": "smoke_fail", "val_bpb": None,
                        "description": f"SMOKE FAIL: {s_msg[:80]}",
                    })
                    os.makedirs(exp_dir, exist_ok=True)
                    with open(os.path.join(exp_dir, "optimizer.dsl"), "w") as f:
                        f.write(dsl_text)
                    with open(os.path.join(exp_dir, "optimizer.py"), "w") as f:
                        f.write(py_code)
                    with open(os.path.join(exp_dir, "smoke_error.txt"), "w") as f:
                        f.write(s_msg)
                    append_result(ts, experiment_num, dsl_name, 0.0, 0.0, "smoke_fail",
                                  f"SMOKE FAIL: {s_msg[:80]}")
                    continue

            # ── 4. 注入当前优化器 ─────────────────────────────────────────
            # 写 current_dsl_opt.py
            with open(CUR_OPT_PATH, "w") as f:
                f.write(py_code)

            # 提取 lr / wd，写 current_dsl_config.py
            matrix_lr    = hparams.get("lr",  hparams.get("learning_rate", 0.02))
            weight_decay = hparams.get("wd",  hparams.get("weight_decay",  0.1))
            dsl_cfg_content = (
                f"# Auto-generated by dsl_agent.py  [{ts}]\n"
                f"# DSL name: {dsl_name}\n\n"
                f"DSL_NAME     = {repr(dsl_name)}\n"
                f"MATRIX_LR    = {repr(float(matrix_lr))}\n"
                f"WEIGHT_DECAY = {repr(float(weight_decay))}\n"
            )
            with open(CUR_CFG_PATH, "w") as f:
                f.write(dsl_cfg_content)

            print(f"[DSL-Agent] 已写入 current_dsl_opt.py + current_dsl_config.py")

            if args.skip_training:
                print("[DSL-Agent] --skip_training，跳过训练")
                save_experiment(exp_dir, dsl_text, py_code, hparams,
                                {"status": "skipped"}, "")
                continue

            # ── 5. 训练 ────────────────────────────────────────────────────
            log = run_training(exp_dir, experiment_num, ts)

            # ── 6. 解析结果 ────────────────────────────────────────────────
            val_bpb, memory_gb, is_crash, extra, logged_name = parse_results(log)

            result_dict = {
                "ts": ts, "exp_id": experiment_num,
                "dsl_name": dsl_name, "commit_msg": commit_msg,
                "reasoning": reasoning,
                "dsl_hparams": hparams,
                "val_bpb": val_bpb, "memory_gb": memory_gb,
                "is_crash": is_crash,
                **extra,
            }

            if is_crash:
                print("[DSL-Agent] ✗ 训练崩溃！最后 30 行：")
                print("\n".join(log.split("\n")[-30:]))
                status = "crash"
                result_dict["status"] = "crash"
                prev_dsls.append({
                    "exp_id": experiment_num, "ts": ts,
                    "dsl_name": dsl_name, "dsl_text": dsl_text,
                    "status": "crash", "val_bpb": None,
                    "description": "CRASH",
                })
                append_result(ts, experiment_num, dsl_name, 0.0, 0.0, "crash",
                              f"CRASH: {commit_msg}")
            else:
                if val_bpb < best_bpb:
                    status = "keep"
                    print(f"[DSL-Agent] ✅ 改进！val_bpb {val_bpb:.6f} < {best_bpb:.6f} → KEEP")
                    # 保留当前 current_dsl_opt.py（已写入，不需要操作）
                else:
                    status = "discard"
                    print(f"[DSL-Agent] ↓ 无改进：val_bpb {val_bpb:.6f} >= {best_bpb:.6f} → DISCARD")

                result_dict["status"] = status
                append_result(ts, experiment_num, dsl_name, val_bpb, memory_gb,
                              status, commit_msg, extra)
                print(f"[DSL-Agent] 结果: val_bpb={val_bpb:.6f}  "
                      f"steps={extra.get('num_steps','')}  "
                      f"tokens={extra.get('total_tokens_M','')}M  "
                      f"mfu={extra.get('mfu_percent','')}%  "
                      f"mem={memory_gb}GB  [{status}]")

                prev_dsls.append({
                    "exp_id": experiment_num, "ts": ts,
                    "dsl_name": dsl_name, "dsl_text": dsl_text,
                    "status": status, "val_bpb": val_bpb,
                    "description": commit_msg,
                })

            # ── 7. 保存实验产物 ────────────────────────────────────────────
            save_experiment(exp_dir, dsl_text, py_code, hparams, result_dict, log)
            print(f"[DSL-Agent] 实验记录已保存: {exp_dir}")

        except KeyboardInterrupt:
            print("\n[DSL-Agent] 收到 Ctrl+C，退出")
            sys.exit(0)
        except Exception as e:
            print(f"[DSL-Agent] 循环异常: {e}")
            traceback.print_exc()
            print("[DSL-Agent] 等待 30s 后重试...")
            time.sleep(30)


if __name__ == "__main__":
    main()
