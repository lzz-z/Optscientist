"""
test_from_output.py

从 llm_raw_output.txt 开始测试完整流程（跳过 LLM 推理）：

流程：
  1. 读取 llm_raw_output.txt（或指定的 JSON 文件）
  2. 解析 JSON → optimizer_specs，统一命名为 opt1, opt2, ...
  3. 编译 DSL → PyTorch 优化器代码
  4. 快速冒烟测试：在小型虚拟模型上跑 N 步，验证前向/反向/参数更新
  5. 保存优化器文件到 optimizers/ 并更新 __init__.py
  6. 生成训练配置文件
  7. （可选）只训练新设计的优化器（opt1, opt2, ...），不跑 baseline

用法示例：
  # 只做编译 + 冒烟测试（不训练）
  python agent/test_from_output.py --skip_training

  # 完整流程（编译 + 冒烟 + 训练新优化器）
  python agent/test_from_output.py

  # 指定其他 JSON 文件
  python agent/test_from_output.py --input agent/cached_optimizers.json

  # 冒烟测试跑 50 步
  python agent/test_from_output.py --smoke_steps 50 --skip_training

  # 同时训练 baseline 对比
  python agent/test_from_output.py --with_baseline
"""

import os
import sys
import re
import json
import time
import argparse
import textwrap
import traceback
import subprocess
from pathlib import Path

import torch
import torch.nn as nn

# ─── 路径配置 ──────────────────────────────────────────────────────────────────
SCRIPT_DIR  = Path(__file__).resolve().parent
REPO_DIR    = SCRIPT_DIR.parent          # nanoGPT_visual/
AUTO_DESIGN = REPO_DIR / "auto_design"
OPTIMIZERS  = REPO_DIR / "optimizers"
CONFIG_DIR  = REPO_DIR / "config"
AGENT_DIR   = SCRIPT_DIR

sys.path.insert(0, str(AUTO_DESIGN))
sys.path.insert(0, str(REPO_DIR))


# ─── ANSI 颜色 ─────────────────────────────────────────────────────────────────
GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
RESET  = "\033[0m"
BOLD   = "\033[1m"

def ok(msg):    print(f"{GREEN}  ✓ {msg}{RESET}")
def fail(msg):  print(f"{RED}  ✗ {msg}{RESET}")
def warn(msg):  print(f"{YELLOW}  ⚠ {msg}{RESET}")
def info(msg):  print(f"{CYAN}  · {msg}{RESET}")
def header(msg):print(f"\n{BOLD}{'='*55}\n  {msg}\n{'='*55}{RESET}")


# ─── 1. 读取并解析 JSON ────────────────────────────────────────────────────────
def load_optimizer_specs(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        raw = f.read()

    # 去掉 markdown 代码块包裹
    raw = re.sub(r"```(?:json)?\s*", "", raw).strip().rstrip("`").strip()

    try:
        obj = json.loads(raw)
        if isinstance(obj, list):
            return obj
    except json.JSONDecodeError:
        pass

    match = re.search(r"\[.*\]", raw, re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group(0))
            if isinstance(obj, list):
                return obj
        except json.JSONDecodeError:
            pass

    raise ValueError(f"无法从文件中解析 JSON 数组:\n{raw[:500]}")


# ─── 2. DSL 编译 ───────────────────────────────────────────────────────────────
def compile_optimizer(name: str, dsl: str) -> tuple[bool, str, dict]:
    """
    编译 DSL → PyTorch 优化器代码。
    返回 (ok, code_or_error, hparam_dict)
      hparam_dict: DSL 中 `hparam` 行声明的超参默认值，如 {'lr': 1e-3, 'beta2': 0.99}
    """
    from DSL_compiler import compile_dsl_to_torch
    class_name = "".join(p.capitalize() for p in name.split("_")) + "Optimizer"
    # 基础默认值（编译器内置，优先级低于 DSL hparam 声明）
    defaults = dict(lr=3e-4, beta1=0.9, beta2=0.999, eps=1e-8, wd=0.0,
                    gamma=0.01, ns_steps=5)
    result = compile_dsl_to_torch(dsl, class_name=class_name,
                                  kind_hint="Any", defaults=defaults)
    if not result.ok:
        return False, "\n".join(result.errors), {}
    return True, result.python_code, (result.hparams or {})


# ─── 3. 冒烟测试 ───────────────────────────────────────────────────────────────
class _TinyModel(nn.Module):
    """
    用于冒烟测试的极小模型。
    包含：
      - 两个 Linear（2D weight）：覆盖 Mat2D 矩阵优化器（polar/block_inv_sqrt）
      - bias / LayerNorm：覆盖 Vec1D 参数
    """
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(16, 32)          # weight: (32,16), bias: (32,)
        self.norm = nn.LayerNorm(32)           # weight: (32,), bias: (32,)
        self.fc2 = nn.Linear(32, 16)          # weight: (16,32), bias: (16,)
        self.head = nn.Linear(16, 1, bias=False)  # weight: (1,16)

    def forward(self, x):
        x = torch.relu(self.norm(self.fc1(x)))
        x = torch.relu(self.fc2(x))
        return self.head(x)


def smoke_test(name: str, py_code: str, n_steps: int = 20) -> tuple[bool, str]:
    """
    动态执行编译后的优化器代码，在小模型上跑 n_steps 步。
    检查：
      - 代码可执行（无语法/运行时错误）
      - loss 是有限数（非 NaN/Inf）
      - 参数确实被更新
    返回 (passed, detail_message)
    """
    # 重命名类名为 _SmokeOpt，避免与已注册的类冲突
    class_name = "".join(p.capitalize() for p in name.split("_")) + "Optimizer"
    test_code  = py_code.replace(class_name, "_SmokeOpt")
    test_code  = test_code.replace("CompiledOptimizer", "_SmokeOpt")

    ns = {}
    try:
        exec(test_code, ns)
    except Exception as e:
        return False, f"exec 失败: {e}\n{traceback.format_exc()}"

    OptClass = ns.get("_SmokeOpt")
    if OptClass is None:
        return False, "找不到优化器类 _SmokeOpt"

    model = _TinyModel()
    try:
        opt = OptClass(model.parameters(), lr=1e-3)
    except Exception as e:
        return False, f"初始化失败: {e}"

    params_before = [p.clone().detach() for p in model.parameters()]

    losses = []
    try:
        for step in range(n_steps):
            x = torch.randn(8, 16)
            y = torch.randn(8, 1)
            opt.zero_grad()
            pred = model(x)
            loss = nn.functional.mse_loss(pred, y)
            loss.backward()
            opt.step()
            losses.append(loss.item())
    except Exception as e:
        return False, f"训练步骤 {step} 失败: {e}\n{traceback.format_exc()}"

    # 检查 loss 有限性
    if any(not torch.isfinite(torch.tensor(l)) for l in losses):
        bad = [i for i, l in enumerate(losses) if not torch.isfinite(torch.tensor(l))]
        return False, f"loss 出现 NaN/Inf，在步骤: {bad}"

    # 检查参数是否被更新
    params_after = list(model.parameters())
    all_unchanged = all(
        torch.allclose(b, a.detach())
        for b, a in zip(params_before, params_after)
    )
    if all_unchanged:
        return False, "参数未被更新（梯度可能为 0 或优化器未工作）"

    loss_delta = losses[0] - losses[-1]
    return True, (f"loss: {losses[0]:.4f} → {losses[-1]:.4f} "
                  f"(Δ={loss_delta:+.4f}), {n_steps} 步全部有限")


# ─── 4. 保存优化器文件 ─────────────────────────────────────────────────────────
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

# ─────────────────────────────────────────────────────────────────────────────
# 训练配置模板
# 固定部分: dataset, 模型架构, max_iters, batch 等
# 超参部分: 优先使用 DSL hparam 声明的值；未声明则用以下默认值
# ─────────────────────────────────────────────────────────────────────────────
CONFIG_TEMPLATE = """\
# 自动生成的训练配置: {name}
# 设计直觉: {intuition}
# 超参数来源: {hparam_source}

out_dir = 'out-cmp-{name}'
eval_interval = 250
eval_iters = 200
log_interval = 10

always_save_checkpoint = False

wandb_log = False
wandb_project = 'optimizer_search'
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
learning_rate = {learning_rate}
max_iters = 5000
lr_decay_iters = 5000
min_lr = {min_lr}
weight_decay = {weight_decay}
beta1 = {beta1}
beta2 = {beta2}

warmup_iters = 100
track_memory = True
"""

# 当 DSL 未声明 hparam 时使用的回退默认值
_DEFAULT_TRAIN_HPARAMS = dict(
    learning_rate = 1e-3,
    min_lr        = 1e-4,
    weight_decay  = 0.1,
    beta1         = 0.9,
    beta2         = 0.99,
)


def build_config_str(name: str, intuition: str, hparams: dict) -> str:
    """
    生成训练配置字符串。
    hparams: DSL 声明的超参（可为空）；未覆盖项用 _DEFAULT_TRAIN_HPARAMS。
    DSL 使用 'lr'，训练配置使用 'learning_rate'，此处统一映射。
    """
    # 合并：DSL 声明 > 默认值
    merged = dict(_DEFAULT_TRAIN_HPARAMS)

    # DSL 'lr' → 训练配置 'learning_rate'
    if "lr" in hparams:
        merged["learning_rate"] = hparams["lr"]
    # 其余 key 名称与训练配置相同的直接覆盖
    for k in ("beta1", "beta2", "weight_decay"):
        if k in hparams:
            merged[k] = hparams[k]
    # 'wd' → 'weight_decay'
    if "wd" in hparams:
        merged["weight_decay"] = hparams["wd"]

    # min_lr = lr * 0.1（若 DSL 未单独声明）
    if "lr" in hparams:
        merged["min_lr"] = hparams["lr"] * 0.1

    if hparams:
        declared = ", ".join(f"{k}={v}" for k, v in hparams.items())
        source = f"DSL hparam declarations ({declared})"
    else:
        source = "compiler defaults (no hparam in DSL)"

    return CONFIG_TEMPLATE.format(
        name=name,
        intuition=intuition,
        hparam_source=source,
        **merged,
    )


def save_optimizer(name: str, intuition: str, dsl: str, py_code: str) -> Path:
    dsl_commented = "\n".join("# " + l for l in dsl.strip().splitlines())
    class_name    = "".join(p.capitalize() for p in name.split("_")) + "Optimizer"
    opt_class     = "".join(p.capitalize() for p in name.split("_")) + "Compiled"

    py_code_renamed = py_code.replace(class_name, opt_class)
    py_code_renamed = py_code_renamed.replace("CompiledOptimizer", opt_class)

    wrapper_code = OPTIMIZER_WRAPPER_TEMPLATE.format(
        name          = name,
        intuition     = intuition,
        dsl_commented = dsl_commented,
        compiled_code = py_code_renamed,
        wrapper_class = class_name,
        opt_class     = opt_class,
        display_name  = name.upper(),
    )

    out_path = OPTIMIZERS / f"{name}.py"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(wrapper_code)
    return out_path


def update_init_py(name: str):
    class_name = "".join(p.capitalize() for p in name.split("_")) + "Optimizer"
    init_path  = OPTIMIZERS / "__init__.py"
    with open(init_path, encoding="utf-8") as f:
        content = f.read()

    import_line = f"from .{name} import {class_name}"
    dict_line   = f"    '{name}': {class_name},"

    if import_line not in content:
        content = re.sub(
            r"(from \.\w+ import \w+\n)(?!from \.)",
            lambda m: m.group(0) + import_line + "\n",
            content, count=1
        )
        if import_line not in content:
            content = import_line + "\n" + content

    if dict_line not in content:
        content = content.replace(
            "OPTIMIZERS = {",
            f"OPTIMIZERS = {{\n{dict_line}"
        )

    with open(init_path, "w", encoding="utf-8") as f:
        f.write(content)


def save_config(name: str, intuition: str, hparams: dict = None) -> Path:
    """生成训练配置，优先使用 DSL 声明的 hparam 值。"""
    cfg_path = CONFIG_DIR / f"train_shakespeare_char_{name}.py"
    with open(cfg_path, "w", encoding="utf-8") as f:
        f.write(build_config_str(name, intuition, hparams or {}))
    return cfg_path


# ─── 5. 运行训练 ───────────────────────────────────────────────────────────────
def run_training(name: str, config_path: Path) -> dict:
    cmd = [sys.executable, "train.py", str(config_path),
           f"--optimizer_name={name}"]
    print(f"\n[Training] {name}  cmd: {' '.join(cmd)}")
    start = time.time()
    try:
        proc = subprocess.run(cmd, cwd=str(REPO_DIR),
                              capture_output=False, timeout=3600)
        status = "success" if proc.returncode == 0 else "failed"
    except subprocess.TimeoutExpired:
        status = "timeout"
    except Exception as e:
        status = f"error: {e}"
    elapsed = time.time() - start
    return {"name": name, "status": status, "elapsed_s": round(elapsed, 1)}


# ─── 主函数 ────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="从 llm_raw_output.txt 开始测试优化器全流程",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input", type=str,
        default=str(AGENT_DIR / "llm_raw_output.txt"),
        help="JSON 输入文件路径（默认: agent/llm_raw_output.txt）",
    )
    parser.add_argument(
        "--smoke_steps", type=int, default=20,
        help="冒烟测试步数（默认: 20）",
    )
    parser.add_argument(
        "--skip_training", action="store_true",
        help="跳过完整训练（只做编译 + 冒烟测试）",
    )
    parser.add_argument(
        "--skip_smoke", action="store_true",
        help="跳过冒烟测试（仅编译 + 保存 + 训练）",
    )
    parser.add_argument(
        "--with_baseline", action="store_true",
        help="训练时额外跑 adamw/adam baseline 对比（默认只训练新设计的优化器）",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"{RED}错误: 找不到输入文件 {input_path}{RESET}")
        sys.exit(1)

    # ── 步骤 1: 读取 JSON ──────────────────────────────────────────────────────
    header("步骤 1 · 读取 LLM 输出")
    info(f"文件: {input_path}")
    try:
        specs = load_optimizer_specs(input_path)
        ok(f"解析到 {len(specs)} 个优化器")
        for s in specs:
            info(f"  · {s.get('name', '?')} — {s.get('intuition','')[:60]}...")
    except Exception as e:
        fail(f"解析失败: {e}")
        sys.exit(1)

    # ── 步骤 2~4: 编译 + 冒烟 + 保存 ─────────────────────────────────────────
    header("步骤 2-4 · 编译 / 冒烟测试 / 保存")

    compiled_names = []
    report = []

    for idx, spec in enumerate(specs, start=1):
        orig_name = re.sub(r"[^a-z0-9_]", "_", spec.get("name","unnamed").strip().lower())
        name      = f"opt{idx}"           # 统一命名为 opt1, opt2, ...
        dsl       = spec.get("dsl", "").strip()
        intuition = spec.get("intuition", "").strip()

        print(f"\n{BOLD}── {name}  ({orig_name}) ──{RESET}")
        info(f"DSL:\n{textwrap.indent(dsl, '      ')}")

        entry = {"name": name, "dsl": dsl, "intuition": intuition}

        # 编译
        try:
            compile_ok, payload, dsl_hparams = compile_optimizer(name, dsl)
        except Exception as e:
            compile_ok, payload, dsl_hparams = False, str(e), {}

        if not compile_ok:
            fail(f"DSL 编译失败:\n{textwrap.indent(payload, '      ')}")
            entry.update({"compile_ok": False, "error": payload})
            report.append(entry)
            continue
        ok("DSL 编译成功")
        entry["compile_ok"] = True
        if dsl_hparams:
            info(f"DSL hparam 声明: " + ", ".join(f"{k}={v}" for k, v in dsl_hparams.items()))
        entry["dsl_hparams"] = dsl_hparams

        # 冒烟测试
        if not args.skip_smoke:
            info(f"冒烟测试（{args.smoke_steps} 步）...")
            t0 = time.time()
            smoke_ok, smoke_msg = smoke_test(name, payload, n_steps=args.smoke_steps)
            t1 = time.time()
            if smoke_ok:
                ok(f"冒烟通过  {smoke_msg}  ({t1-t0:.2f}s)")
            else:
                fail(f"冒烟失败: {smoke_msg}")
            entry.update({"smoke_ok": smoke_ok, "smoke_msg": smoke_msg})
            if not smoke_ok:
                report.append(entry)
                continue
        else:
            entry["smoke_ok"] = None

        # 保存
        try:
            out_path = save_optimizer(name, intuition, dsl, payload)
            update_init_py(name)
            cfg_path = save_config(name, intuition, hparams=dsl_hparams)
            ok(f"已保存: {out_path.name}  配置: {cfg_path.name}")
            if dsl_hparams:
                ok(f"配置使用 DSL 声明超参: " +
                   ", ".join(f"{k}={v}" for k, v in dsl_hparams.items()))
        except Exception as e:
            fail(f"保存失败: {e}")
            entry.update({"save_ok": False, "error": str(e)})
            report.append(entry)
            continue

        entry["save_ok"] = True
        compiled_names.append(name)
        report.append(entry)

    # ── 编译报告 ──────────────────────────────────────────────────────────────
    report_path = AGENT_DIR / "compile_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    n_pass = len(compiled_names)
    n_total = len(specs)
    header(f"编译 + 冒烟 汇总：{n_pass}/{n_total} 通过")
    for e in report:
        icon = GREEN + "✓" + RESET if e.get("compile_ok") and e.get("smoke_ok", True) else RED + "✗" + RESET
        print(f"  {icon}  {e['name']:<30}  compile={e.get('compile_ok')}  smoke={e.get('smoke_ok')}")

    if not compiled_names:
        warn("没有可用的优化器，退出。")
        return

    if args.skip_training:
        info("已跳过训练（--skip_training）")
        info(f"编译报告: {report_path}")
        return

    # ── 步骤 5: 数据准备 ──────────────────────────────────────────────────────
    header("步骤 5 · 数据准备")
    data_dir = REPO_DIR / "data" / "shakespeare_char"
    if not (data_dir / "train.bin").exists():
        info("准备 Shakespeare 数据集...")
        subprocess.run(
            [sys.executable, "data/shakespeare_char/prepare.py"],
            cwd=str(REPO_DIR), check=True,
        )
        ok("数据集准备完成")
    else:
        ok("数据集已存在，跳过")

    # ── 步骤 6: 训练 ──────────────────────────────────────────────────────────
    header("步骤 6 · 训练")
    training_results = []

    if args.with_baseline:
        baselines = ["adamw", "adam"]
        info(f"训练 baseline 对比优化器: {baselines}")
        info("baseline 使用与新优化器完全相同的训练配置（公平对比）")
        for opt in baselines:
            # 用同一套 CONFIG_TEMPLATE 生成 baseline 配置，确保超参一致
            cfg = CONFIG_DIR / f"train_shakespeare_char_{opt}_cmp.py"
            with open(cfg, "w", encoding="utf-8") as f:
                f.write(CONFIG_TEMPLATE.format(name=opt, intuition=f"{opt} baseline"))
            result = run_training(opt, cfg)
            training_results.append(result)
    else:
        info("跳过 baseline（使用 --with_baseline 可开启）")

    for name in compiled_names:
        cfg = CONFIG_DIR / f"train_shakespeare_char_{name}.py"
        result = run_training(name, cfg)
        training_results.append(result)

    # ── 保存训练结果 ──────────────────────────────────────────────────────────
    results_path = AGENT_DIR / "training_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(training_results, f, ensure_ascii=False, indent=2)

    header("训练汇总")
    for r in training_results:
        icon = GREEN + "✓" + RESET if r["status"] == "success" else RED + "✗" + RESET
        print(f"  {icon}  {r['name']:<30}  {r['status']:<10}  {r['elapsed_s']}s")
    info(f"训练结果: {results_path}")


if __name__ == "__main__":
    main()
