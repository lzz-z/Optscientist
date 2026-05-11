"""
optimizer_agent.py

使用 Qwen3-Coder-30B-A3B-Instruct (通过 vllm) 自动设计新优化器。

流程：
1. 用 vllm 加载模型（GPU 4,5,6,7）
2. 读取 optimizer_agent_prompt.txt 和 optimizer_design_space.md
3. 调用模型生成若干个 DSL 优化器程序
4. 用 DSL_compiler 编译为 PyTorch 优化器类
5. 将编译结果保存到 optimizers/ 目录
6. 生成对应的训练配置文件（config/）
7. 运行训练并收集结果
"""

import os
import sys
import re
import json
import time
import subprocess
import argparse
import textwrap
from pathlib import Path

# ─── 路径配置 ─────────────────────────────────────────────────────────────────
SCRIPT_DIR  = Path(__file__).resolve().parent
REPO_DIR    = SCRIPT_DIR.parent                          # nanoGPT_visual/
AUTO_DESIGN = REPO_DIR / "auto_design"
OPTIMIZERS  = REPO_DIR / "optimizers"
CONFIG_DIR  = REPO_DIR / "config"
AGENT_DIR   = SCRIPT_DIR

MODEL_PATH  = (
    os.environ.get("OPTSCIENIST_MODEL_PATH")
    or os.environ.get("AUTORESEARCH_VLLM_MODEL")
    or "Qwen/Qwen3-Coder-30B-A3B-Instruct"
)

# 把项目根目录加入 Python 路径，以便 import DSL_compiler
sys.path.insert(0, str(AUTO_DESIGN))
sys.path.insert(0, str(REPO_DIR))

# ─── 读取设计文档 ─────────────────────────────────────────────────────────────
def load_docs() -> tuple[str, str]:
    prompt_path = AUTO_DESIGN / "optimizer_agent_prompt.txt"
    dsl_spec    = AUTO_DESIGN / "optimizer_design_space.md"
    with open(prompt_path, encoding="utf-8") as f:
        prompt_base = f.read()
    with open(dsl_spec, encoding="utf-8") as f:
        spec = f.read()
    return prompt_base, spec


# ─── 构建对话消息 ─────────────────────────────────────────────────────────────
def build_messages(prompt_base: str, spec: str, n_optimizers: int = 4) -> list[dict]:
    system_msg = textwrap.dedent(f"""\
        {prompt_base}

        === DSL Specification (full) ===
        {spec}
        """)

    user_msg = textwrap.dedent(f"""\
        Design {n_optimizers} novel optimizers using the DSL above.

        Rules:
        - Each optimizer must be different from Adam/AdamW/SGD in a meaningful way.
        - Use the exact DSL syntax:
            state <name> = <expr>
            update = <expr>
        - You may use: EMA, square, sqrt, sign, norm, +, -, *, /
        - Use the explicit EMA formula (no EMA() call):
            e.g.  state m = beta1 * m + (1 - beta1) * grad
        - Do NOT generate Python code; only DSL programs.
        - Return each optimizer as a JSON object inside a JSON array, with keys:
            "name"      : short identifier (snake_case, no spaces)
            "dsl"       : the DSL program text
            "intuition" : 1-2 sentence design explanation

        Return ONLY the JSON array, no extra text.
        Example format:
        [
          {{
            "name": "my_opt",
            "dsl": "state m = beta1 * m + (1 - beta1) * grad\\nupdate = sign(m)",
            "intuition": "Sign-based momentum for memory efficiency."
          }}
        ]
        """)

    return [
        {"role": "system",  "content": system_msg},
        {"role": "user",    "content": user_msg},
    ]


# ─── vllm 推理 ────────────────────────────────────────────────────────────────
def generate_with_vllm(messages: list[dict], max_tokens: int = 2048) -> str:
    """使用 vllm 离线推理（LLM 类），4-GPU tensor parallel。"""
    from vllm import LLM, SamplingParams

    print(f"[Agent] 加载模型: {MODEL_PATH}")
    print(f"[Agent] 使用 CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'not set')}")

    llm = LLM(
        model=MODEL_PATH,
        tensor_parallel_size=4,
        trust_remote_code=True,
        max_model_len=8192,
        dtype="bfloat16",
    )

    sampling_params = SamplingParams(
        temperature=0.7,
        top_p=0.9,
        max_tokens=max_tokens,
        stop=None,
    )

    # 将对话格式化为文本（用 tokenizer chat template）
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    print("[Agent] 开始推理...")
    outputs = llm.generate([text], sampling_params)
    result  = outputs[0].outputs[0].text
    print(f"[Agent] 推理完成，输出长度: {len(result)} 字符")
    return result


# ─── 解析 LLM 输出中的 JSON ───────────────────────────────────────────────────
def extract_json_array(raw: str) -> list[dict]:
    """从模型回复中提取 JSON 数组（允许有 markdown 代码块）。"""
    # 去掉 ```json ... ``` 包裹
    raw = re.sub(r"```(?:json)?\s*", "", raw).strip()
    raw = raw.rstrip("`").strip()

    # 尝试直接解析
    try:
        obj = json.loads(raw)
        if isinstance(obj, list):
            return obj
    except json.JSONDecodeError:
        pass

    # 尝试找 [ ... ] 块
    match = re.search(r"\[.*\]", raw, re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group(0))
            if isinstance(obj, list):
                return obj
        except json.JSONDecodeError:
            pass

    raise ValueError(f"无法从模型输出中解析 JSON 数组:\n{raw[:500]}")


# ─── DSL 编译 ─────────────────────────────────────────────────────────────────
def compile_optimizer(name: str, dsl: str) -> tuple[bool, str]:
    """编译 DSL，返回 (ok, python_code_or_error)。"""
    from DSL_compiler import compile_dsl_to_torch

    class_name = "".join(p.capitalize() for p in name.split("_")) + "Optimizer"
    defaults = dict(lr=3e-4, beta1=0.9, beta2=0.999, eps=1e-8, wd=0.0)
    result = compile_dsl_to_torch(dsl, class_name=class_name, kind_hint="Any", defaults=defaults)

    if not result.ok:
        return False, "\n".join(result.errors)
    return True, result.python_code


# ─── 保存优化器文件 ───────────────────────────────────────────────────────────
OPTIMIZER_WRAPPER_TEMPLATE = '''\
"""
{name} 优化器 (DSL 自动生成)
设计直觉: {intuition}

DSL 程序:
{dsl_commented}
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'auto_design'))

{compiled_code}


class {wrapper_class}:
    @staticmethod
    def create(model, config):
        learning_rate = config.get('learning_rate', 3e-4)
        weight_decay  = config.get('weight_decay',  0.1)
        beta1         = config.get('beta1',   0.9)
        beta2         = config.get('beta2',   0.999)
        eps           = config.get('eps',     1e-8)

        param_dict = {{pn: p for pn, p in model.named_parameters() if p.requires_grad}}
        decay_params   = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() <  2]
        optim_groups = [
            {{'params': decay_params,   'weight_decay': weight_decay}},
            {{'params': nodecay_params, 'weight_decay': 0.0}},
        ]
        print(f"[{display_name}] decay params: {{len(decay_params)}}, nodecay: {{len(nodecay_params)}}")
        return {opt_class}(optim_groups, lr=learning_rate, beta1=beta1, beta2=beta2, eps=eps, wd=weight_decay)
'''


def save_optimizer(name: str, intuition: str, dsl: str, py_code: str) -> Path:
    """将编译好的优化器保存到 optimizers/<name>.py，并更新 __init__.py。"""
    # 去掉编译代码中的 'import torch' 行（__init__.py 文件中会统一导入）
    # 其实我们保留，因为文件是独立的
    dsl_commented = "\n".join("# " + l for l in dsl.strip().splitlines())
    class_name = "".join(p.capitalize() for p in name.split("_")) + "Optimizer"
    opt_class  = "".join(p.capitalize() for p in name.split("_")) + "Compiled"

    # 把编译代码中的类名改为 opt_class，避免与 wrapper 类名重复
    py_code_renamed = py_code.replace(
        class_name.replace("Optimizer", ""),
        opt_class.replace("Compiled", ""),
    )
    # 直接重命名 CompiledOptimizer -> {opt_class}
    py_code_renamed = py_code_renamed.replace("CompiledOptimizer", opt_class)

    wrapper_code = OPTIMIZER_WRAPPER_TEMPLATE.format(
        name=name,
        intuition=intuition,
        dsl_commented=dsl_commented,
        compiled_code=py_code_renamed,
        wrapper_class=class_name,
        opt_class=opt_class,
        display_name=name.upper(),
    )

    out_path = OPTIMIZERS / f"{name}.py"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(wrapper_code)
    print(f"[Agent] 已保存优化器: {out_path}")

    # 更新 optimizers/__init__.py
    _update_init_py(name, class_name)
    return out_path


def _update_init_py(name: str, class_name: str):
    init_path = OPTIMIZERS / "__init__.py"
    with open(init_path, encoding="utf-8") as f:
        content = f.read()

    import_line = f"from .{name} import {class_name}"
    dict_line   = f"    '{name}': {class_name},"

    if import_line not in content:
        # 在最后一个 from ... import 后面插入新的 import
        content = re.sub(
            r"(from \.\w+ import \w+\n)(?!from \.)",
            lambda m: m.group(0) + import_line + "\n",
            content,
            count=1
        )
        if import_line not in content:
            # fallback：直接追加到 import 块末尾
            content = import_line + "\n" + content

    if dict_line not in content:
        content = content.replace(
            "OPTIMIZERS = {",
            f"OPTIMIZERS = {{\n{dict_line}"
        )
        # 修正多余的大括号
        content = content.replace(
            f"OPTIMIZERS = {{\n{dict_line}\n    '",
            f"OPTIMIZERS = {{\n{dict_line}\n    '"
        )

    with open(init_path, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"[Agent] 已更新 __init__.py: 添加 {name}")


# ─── 生成训练配置文件 ─────────────────────────────────────────────────────────
CONFIG_TEMPLATE = """\
# 自动生成的训练配置: {name}
# 设计直觉: {intuition}

out_dir = 'out-shakespeare-char-{name}'
eval_interval = 250
eval_iters = 200
log_interval = 10

always_save_checkpoint = False

wandb_log = False
wandb_project = 'shakespeare-char'
wandb_run_name = '{name}'

dataset = 'shakespeare_char'
gradient_accumulation_steps = 1
batch_size = 64
block_size = 256

n_layer = 6
n_head = 6
n_embd = 384
dropout = 0.2

optimizer_name = '{name}'
learning_rate = 1e-3
max_iters = 5000
lr_decay_iters = 5000
min_lr = 1e-4
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.99

warmup_iters = 100
track_memory = True
"""


def save_config(name: str, intuition: str) -> Path:
    cfg_path = CONFIG_DIR / f"train_shakespeare_char_{name}.py"
    with open(cfg_path, "w", encoding="utf-8") as f:
        f.write(CONFIG_TEMPLATE.format(name=name, intuition=intuition))
    print(f"[Agent] 已保存配置: {cfg_path}")
    return cfg_path


# ─── 运行训练 ─────────────────────────────────────────────────────────────────
def run_training(name: str, config_path: Path) -> dict:
    """在 REPO_DIR 中运行单个优化器的训练，返回结果摘要。"""
    cmd = [
        sys.executable, "train.py",
        str(config_path),
        f"--optimizer_name={name}",
    ]
    print(f"\n[Training] 开始训练: {name}")
    print(f"[Training] 命令: {' '.join(cmd)}")

    start = time.time()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(REPO_DIR),
            capture_output=False,  # 输出到终端
            timeout=3600,
        )
        elapsed = time.time() - start
        status = "success" if proc.returncode == 0 else "failed"
    except subprocess.TimeoutExpired:
        elapsed = time.time() - start
        status  = "timeout"
    except Exception as e:
        elapsed = time.time() - start
        status  = f"error: {e}"

    result = {"name": name, "status": status, "elapsed_s": round(elapsed, 1)}
    print(f"[Training] {name}: {status} ({elapsed:.0f}s)")
    return result


# ─── 主流程 ───────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Optimizer Agent: 自动设计并训练优化器")
    parser.add_argument("--n_optimizers", type=int, default=4,
                        help="让模型生成的优化器数量 (default: 4)")
    parser.add_argument("--skip_llm", action="store_true",
                        help="跳过 LLM 推理，直接从 agent/cached_optimizers.json 加载")
    parser.add_argument("--skip_training", action="store_true",
                        help="只生成优化器，不运行训练")
    parser.add_argument("--max_tokens", type=int, default=3000,
                        help="LLM 最大输出 token 数 (default: 3000)")
    parser.add_argument("--baseline", action="store_true", default=False,
                        help="训练时同时运行 baseline (adamw/adam/lion/sgd) 对比 (default: False)")
    parser.add_argument("--with_baseline", action="store_true",
                        help="等同于 --baseline，显式开启 baseline 对比训练")
    args = parser.parse_args()
    # --with_baseline 是 --baseline 的别名
    if args.with_baseline:
        args.baseline = True

    cache_path = AGENT_DIR / "cached_optimizers.json"

    # ── 步骤 1: LLM 生成 DSL ──
    if args.skip_llm and cache_path.exists():
        print(f"[Agent] 跳过 LLM，从缓存加载: {cache_path}")
        with open(cache_path, encoding="utf-8") as f:
            optimizer_specs = json.load(f)
    else:
        prompt_base, spec = load_docs()
        messages = build_messages(prompt_base, spec, args.n_optimizers)
        raw_output = generate_with_vllm(messages, max_tokens=args.max_tokens)

        # 保存原始输出
        raw_path = AGENT_DIR / "llm_raw_output.txt"
        with open(raw_path, "w", encoding="utf-8") as f:
            f.write(raw_output)
        print(f"[Agent] 原始输出已保存: {raw_path}")

        optimizer_specs = extract_json_array(raw_output)
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(optimizer_specs, f, ensure_ascii=False, indent=2)
        print(f"[Agent] 解析到 {len(optimizer_specs)} 个优化器")

    # ── 步骤 2: 编译 + 保存 ──
    compiled_names = []
    compile_report = []

    for spec in optimizer_specs:
        name      = spec.get("name", "unnamed").strip()
        dsl       = spec.get("dsl",  "").strip()
        intuition = spec.get("intuition", "").strip()

        # 清理名称
        name = re.sub(r"[^a-z0-9_]", "_", name.lower())
        if not name:
            name = f"agent_opt_{len(compiled_names)}"

        print(f"\n{'='*50}")
        print(f"[Agent] 处理优化器: {name}")
        print(f"[Agent] 直觉: {intuition}")
        print(f"[Agent] DSL:\n{dsl}\n")

        ok, payload = compile_optimizer(name, dsl)
        entry = {"name": name, "dsl": dsl, "intuition": intuition,
                 "compile_ok": ok}

        if not ok:
            print(f"[Agent] ❌ 编译失败: {payload}")
            entry["error"] = payload
            compile_report.append(entry)
            continue

        save_optimizer(name, intuition, dsl, payload)
        save_config(name, intuition)
        compiled_names.append(name)
        compile_report.append(entry)
        print(f"[Agent] ✓ {name} 编译并保存成功")

    # 保存编译报告
    report_path = AGENT_DIR / "compile_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(compile_report, f, ensure_ascii=False, indent=2)
    print(f"\n[Agent] 编译报告: {report_path}")
    print(f"[Agent] 成功编译: {len(compiled_names)} / {len(optimizer_specs)} 个优化器")

    if not compiled_names:
        print("[Agent] 没有成功编译的优化器，退出。")
        return

    if args.skip_training:
        print("[Agent] 跳过训练（--skip_training）")
        return

    # ── 步骤 3: 确保数据已准备 ──
    data_dir = REPO_DIR / "data" / "shakespeare_char"
    if not (data_dir / "train.bin").exists():
        print("[Agent] 准备 Shakespeare 数据集...")
        subprocess.run(
            [sys.executable, "data/shakespeare_char/prepare.py"],
            cwd=str(REPO_DIR), check=True
        )

    # ── 步骤 4: 训练 baseline ──
    training_results = []
    if args.baseline:
        baselines = ["adamw", "adam", "lion", "sgd"]
        print(f"\n[Agent] 训练 baseline 优化器: {baselines}")
        for opt in baselines:
            cfg_path = CONFIG_DIR / f"train_shakespeare_char_{opt}.py"
            if not cfg_path.exists():
                cfg_path = CONFIG_DIR / "train_shakespeare_char.py"
            result = run_training(opt, cfg_path)
            training_results.append(result)

    # ── 步骤 5: 训练新设计的优化器 ──
    for name in compiled_names:
        cfg_path = CONFIG_DIR / f"train_shakespeare_char_{name}.py"
        result = run_training(name, cfg_path)
        training_results.append(result)

    # ── 步骤 6: 保存训练结果 ──
    results_path = AGENT_DIR / "training_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(training_results, f, ensure_ascii=False, indent=2)
    print(f"\n[Agent] 训练结果已保存: {results_path}")

    # ── 步骤 7: 生成对比图 ──
    pareto_script = REPO_DIR / "plot_pareto_frontier.py"
    if pareto_script.exists():
        print("\n[Agent] 生成帕累托前沿图...")
        subprocess.run(
            [sys.executable, "plot_pareto_frontier.py"],
            cwd=str(REPO_DIR)
        )

    # ── 汇总 ──
    print("\n" + "="*50)
    print("训练汇总:")
    print("="*50)
    for r in training_results:
        icon = "✓" if r["status"] == "success" else "✗"
        print(f"  {icon} {r['name']:<25} {r['status']:<10} {r['elapsed_s']}s")
    print("="*50)


if __name__ == "__main__":
    main()
