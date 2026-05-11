"""
OpenEvolve Evaluator for DSL Optimizer Search
==============================================
每次评估流程：
  1. 从 program_path 读取 Python 包装文件，提取 DSL = \"\"\"...\"\"\" 中的 DSL 文本
  2. 调用 DSL 编译器验证并编译 → PyTorch 优化器代码
  3. 如果编译失败 → 立刻返回低分，并把编译错误作为 artifact 反馈给 LLM
  4. 按多精度 stage（49.8M → 96.0M → 201.1M → 514.3M）顺序运行 train_dsl.py
  5. 每个 stage 使用固定 steps，而不是固定时间
  6. 按是否通过阈值决定是否晋级下一 stage
  7. 聚合跨尺度指标，返回 combined_score / val_bpb / opt_state_mem_mb + artifacts
"""

import os
import re
import sys
import json
import time
import fcntl
import hashlib
import datetime
import subprocess
import textwrap
import functools

try:
    import yaml
except ModuleNotFoundError:
    yaml = None

# ── 路径设置 ────────────────────────────────────────────────────────────────
_EVAL_DIR  = os.path.dirname(os.path.abspath(__file__))
_WORK_DIR  = os.path.abspath(os.path.join(_EVAL_DIR, ".."))
if _WORK_DIR not in sys.path:
    sys.path.insert(0, _WORK_DIR)

from runtime.repo_paths import DSL_COMPILER_DIR as _DSL_COMPILER_PATH, ensure_sys_path

_DSL_COMPILER_DIR = str(_DSL_COMPILER_PATH)

# 加入 DSL 编译器路径
ensure_sys_path(_WORK_DIR, _DSL_COMPILER_DIR)

from runtime.model_profiles import get_model_profile, transformer_matrix_shapes
from openevolve_optimizer.dsl_extensions import apply_extensions, extension_version

_CONFIG_PATH = os.path.join(_EVAL_DIR, "config.yaml")
_DSL_STATE_BYTES = 4  # float32

# ── GPU 池（支持多卡并行评估）────────────────────────────────────────────────
# 锁文件目录：每块 GPU 一个独占锁，评估期间持有，结束后自动释放
_GPU_LOCK_DIR = "/tmp/openevolve_gpu_locks"
_EVAL_CACHE_DIR = os.path.join(_EVAL_DIR, "eval_cache")


def _acquire_gpu() -> tuple[str, int]:
    """
    从 TRAIN_GPU_POOL（逗号分隔）中抢占一块空闲 GPU。
    使用 fcntl 独占锁：非阻塞竞争，全忙时轮询等待（间隔 2s）。
    返回 (gpu_id_str, lock_fd)；调用方完成后必须调用 _release_gpu(lock_fd)。
    若未配置 TRAIN_GPU_POOL，退化为兼容旧行为（读 TRAIN_GPU）。
    """
    pool_str = os.environ.get("TRAIN_GPU_POOL", "")
    if not pool_str:
        return os.environ.get("TRAIN_GPU", "0"), -1

    gpus = [g.strip() for g in pool_str.split(",") if g.strip()]
    os.makedirs(_GPU_LOCK_DIR, exist_ok=True)

    while True:
        for gpu in gpus:
            lock_path = os.path.join(_GPU_LOCK_DIR, f"gpu_{gpu}.lock")
            fd = os.open(lock_path, os.O_CREAT | os.O_WRONLY, 0o644)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return gpu, fd          # 成功获取
            except BlockingIOError:
                os.close(fd)            # 该 GPU 已被占用，继续尝试下一个
        time.sleep(2)                   # 全部 GPU 忙，等待后重试


def _release_gpu(lock_fd: int) -> None:
    """释放 GPU 锁（解除 fcntl 独占锁并关闭文件描述符）。"""
    if lock_fd >= 0:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            os.close(lock_fd)
        except Exception:
            pass


def _extract_dsl(program_path: str) -> tuple[str | None, str | None]:
    """
    从 Python 包装文件中提取 DSL 文本。
    支持格式：DSL = \"\"\"...\"\"\" 或 DSL = '''...'''
    返回 (dsl_text, error_msg)
    """
    with open(program_path, "r") as f:
        content = f.read()

    # 尝试三引号格式（仅匹配行首的 DSL = """...""" 赋值，跳过注释行）
    for quote in ['"""', "'''"]:
        # ^DSL 要求在行首（re.MULTILINE），(.*?) 非贪婪跨行匹配（re.DOTALL）
        pattern = rf'^DSL\s*=\s*{re.escape(quote)}(.*?){re.escape(quote)}'
        m = re.search(pattern, content, re.DOTALL | re.MULTILINE)
        if m:
            return m.group(1).strip(), None

    return None, (
        "Cannot find DSL string in program file.\n"
        "Expected format:\n"
        '  DSL = """\n'
        "  meta kind = Mat2D\n"
        "  ...\n"
        '  """\n'
        f"\nActual file content:\n{content[:400]}"
    )


def _prepare_dsl_for_evaluation(dsl_text: str) -> tuple[str | None, dict, str | None]:
    """
    Apply accepted stage-2 DSL extensions before hashing / compiling.
    Returns (prepared_dsl, metadata, error).
    """
    resolved_text, ext_meta, err = apply_extensions(dsl_text, _EVAL_DIR)
    if err:
        return None, {"dsl_extensions_applied": ext_meta.get("applied_extensions", [])}, err

    metadata = {
        "dsl_extensions_applied": ext_meta.get("applied_extensions", []),
        "dsl_extension_version": extension_version(_EVAL_DIR),
    }
    return resolved_text, metadata, None


def _canonicalize_dsl(dsl_text: str) -> str:
    """Canonicalize DSL text so whitespace/comments do not create fake novelty."""
    normalized = []
    for raw_line in dsl_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if "#" in line:
            line = line.split("#", 1)[0].rstrip()
        if not line:
            continue
        line = re.sub(r"\s+", " ", line)
        normalized.append(line)
    return "\n".join(normalized)


def _cache_salt() -> str:
    """Invalidate cache when compiler or train harness changes."""
    train_path = os.path.join(_WORK_DIR, "trainers", "train_dsl.py")
    profiles_path = os.path.join(_WORK_DIR, "runtime", "model_profiles.py")
    compiler_mtime = 0.0
    train_mtime = 0.0
    profiles_mtime = 0.0
    config_mtime = 0.0
    try:
        compiler_mtime = os.path.getmtime(os.path.join(_DSL_COMPILER_DIR, "DSL_compiler.py"))
    except OSError:
        pass
    try:
        train_mtime = os.path.getmtime(train_path)
    except OSError:
        pass
    try:
        profiles_mtime = os.path.getmtime(profiles_path)
    except OSError:
        pass
    try:
        config_mtime = os.path.getmtime(_CONFIG_PATH)
    except OSError:
        pass
    multiscale_sig = json.dumps(_get_multiscale_config(), sort_keys=True)
    return (
        f"compiler={compiler_mtime:.0f}|train={train_mtime:.0f}|profiles={profiles_mtime:.0f}|"
        f"config={config_mtime:.0f}|multiscale={multiscale_sig}|dsl_ext={extension_version(_EVAL_DIR)}|v4"
    )


def _dsl_cache_key(dsl_text: str) -> str:
    payload = (_canonicalize_dsl(dsl_text) + "\n" + _cache_salt()).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _cache_paths(cache_key: str) -> tuple[str, str]:
    os.makedirs(_EVAL_CACHE_DIR, exist_ok=True)
    json_path = os.path.join(_EVAL_CACHE_DIR, f"{cache_key}.json")
    lock_path = os.path.join(_EVAL_CACHE_DIR, f"{cache_key}.lock")
    return json_path, lock_path


@functools.lru_cache(maxsize=1)
def _legacy_cache_index() -> dict[str, tuple[float, str]]:
    """
    Index historical cache payloads by canonical DSL text so evaluator cache can
    survive changes to cache salt/versioning.
    """
    index: dict[str, tuple[float, str]] = {}
    if not os.path.isdir(_EVAL_CACHE_DIR):
        return index

    for name in os.listdir(_EVAL_CACHE_DIR):
        if not name.endswith(".json"):
            continue
        path = os.path.join(_EVAL_CACHE_DIR, name)
        try:
            with open(path, "r") as f:
                payload = json.load(f)
            artifacts = payload.get("artifacts") or {}
            dsl_text = artifacts.get("resolved_dsl_text") or artifacts.get("dsl_text")
            if not dsl_text:
                continue
            signature = _canonicalize_dsl(str(dsl_text))
            mtime = os.path.getmtime(path)
            best = index.get(signature)
            if best is None or mtime > best[0]:
                index[signature] = (mtime, path)
        except Exception:
            continue
    return index


def _load_cached_payload(dsl_text: str) -> tuple[dict | None, str, str]:
    """
    Load cached evaluator payload for an exact DSL match.
    Returns (payload_or_none, cache_key, cache_json_path).
    """
    cache_key = _dsl_cache_key(dsl_text)
    cache_json_path, cache_lock_path = _cache_paths(cache_key)
    cache_lock_fd = os.open(cache_lock_path, os.O_CREAT | os.O_RDWR, 0o644)
    fcntl.flock(cache_lock_fd, fcntl.LOCK_EX)
    try:
        if not os.path.exists(cache_json_path):
            signature = _canonicalize_dsl(dsl_text)
            legacy = _legacy_cache_index().get(signature)
            if legacy is None:
                return None, cache_key, cache_json_path
            with open(legacy[1], "r") as f:
                cached = json.load(f)
            payload = {
                "metrics": dict(cached.get("metrics", {})),
                "artifacts": dict(cached.get("artifacts", {})),
            }
            payload["artifacts"]["legacy_cache_hit"] = legacy[1]
            return payload, cache_key, cache_json_path
        with open(cache_json_path, "r") as f:
            cached = json.load(f)
        payload = {
            "metrics": dict(cached.get("metrics", {})),
            "artifacts": dict(cached.get("artifacts", {})),
        }
        payload["artifacts"]["cache_hit"] = cache_key
        return payload, cache_key, cache_json_path
    finally:
        try:
            fcntl.flock(cache_lock_fd, fcntl.LOCK_UN)
        finally:
            os.close(cache_lock_fd)


@functools.lru_cache(maxsize=1)
def _load_local_config() -> dict:
    if yaml is None or not os.path.exists(_CONFIG_PATH):
        return {}
    with open(_CONFIG_PATH, "r") as f:
        return yaml.safe_load(f) or {}


def _default_multiscale_config() -> dict:
    return {
        "enabled": True,
        "target_profile_for_mem": "gpt2_514p3m",
        "aggregate_mode": "weighted_zero_for_missing",
        "stages": [
            {
                "name": "stage_49p8m",
                "model_profile": "gpt2_49p8m",
                "num_steps": 300,
                "score_weight": 0.15,
                "promote_max_val_bpb": 1.40,
                "timeout_seconds": 900,
            },
            {
                "name": "stage_96p0m",
                "model_profile": "gpt2_96p0m",
                "num_steps": 300,
                "score_weight": 0.20,
                "promote_max_val_bpb": 1.28,
                "timeout_seconds": 1200,
            },
            {
                "name": "stage_201p1m",
                "model_profile": "gpt2_201p1m",
                "num_steps": 300,
                "score_weight": 0.25,
                "promote_max_val_bpb": 1.18,
                "timeout_seconds": 1800,
            },
            {
                "name": "stage_514p3m",
                "model_profile": "gpt2_514p3m",
                "num_steps": 300,
                "score_weight": 0.40,
                "timeout_seconds": 2400,
            },
        ],
    }


def _get_multiscale_config() -> dict:
    cfg = _load_local_config().get("multiscale_evaluation")
    if not cfg:
        return _default_multiscale_config()
    merged = _default_multiscale_config()
    merged.update(cfg)
    return merged


def _compile_dsl(dsl_text: str):
    """编译 DSL，返回 (compile_result, error_str)"""
    try:
        from DSL_compiler import compile_dsl_to_torch
        result = compile_dsl_to_torch(dsl_text, "CompiledOptimizer")
        if not result.ok:
            return None, "\n".join(result.errors)
        return result, None
    except Exception as e:
        return None, f"Compiler exception: {e}"


def _count_states(compile_result) -> int:
    """计算 DSL 定义的逻辑状态数量（用于日志展示）。"""
    ir = compile_result.ir
    return (
        len(ir.init_states)
        + len(getattr(ir, "scalar_states", []))
        + len(getattr(ir, "global_scalar_states", []))
        + len(getattr(ir, "row_states", []))
        + len(getattr(ir, "col_states", []))
        + len(getattr(ir, "block_states", []))
        + len(ir.mat_left_states)
        + len(ir.mat_right_states)
    )


def _resolve_block_size_token(token: str, compile_result) -> int:
    """Resolve state_block tile token using declared hparams when possible."""
    token = str(token).strip()
    try:
        return max(1, int(float(token)))
    except ValueError:
        pass
    hparams = compile_result.hparams or {}
    if token in hparams:
        return max(1, int(float(hparams[token])))
    # Conservative fallback: unknown size token => treat as dense-ish 1x1 blocks.
    return 1


def _profile_state_geometry(profile_name: str) -> dict[str, int | list[tuple[int, int]]]:
    profile = get_model_profile(profile_name)
    per_block_shapes = transformer_matrix_shapes(profile)
    block_count = profile.depth
    return {
        "block_count": block_count,
        "per_block_shapes": per_block_shapes,
        "full_state_elements": block_count * sum(r * c for r, c in per_block_shapes),
        "row_state_elements": block_count * sum(r for r, _ in per_block_shapes),
        "col_state_elements": block_count * sum(c for _, c in per_block_shapes),
        "left_mat_state_elements": block_count * sum(r * r for r, _ in per_block_shapes),
        "right_mat_state_elements": block_count * sum(c * c for _, c in per_block_shapes),
        "matrix_param_count": block_count * len(per_block_shapes),
    }


def _estimate_block_state_elements(block_rows: int, block_cols: int, profile_name: str) -> int:
    geometry = _profile_state_geometry(profile_name)
    per_block_shapes = geometry["per_block_shapes"]
    total = 0
    for r, c in per_block_shapes:
        total += ((r + block_rows - 1) // block_rows) * ((c + block_cols - 1) // block_cols)
    return geometry["block_count"] * total


def _estimate_state_memory_mb(compile_result, profile_name: str) -> float:
    """按真实 state 形状估算 DSL optimizer state memory。"""
    ir = compile_result.ir
    geometry = _profile_state_geometry(profile_name)
    total_elems = 0
    total_elems += len(ir.init_states) * geometry["full_state_elements"]
    total_elems += len(getattr(ir, "scalar_states", [])) * geometry["matrix_param_count"]
    total_elems += len(getattr(ir, "global_scalar_states", []))
    total_elems += len(getattr(ir, "row_states", [])) * geometry["row_state_elements"]
    total_elems += len(getattr(ir, "col_states", [])) * geometry["col_state_elements"]
    for _, br_token, bc_token in getattr(ir, "block_states", []):
        br = _resolve_block_size_token(br_token, compile_result)
        bc = _resolve_block_size_token(bc_token, compile_result)
        total_elems += _estimate_block_state_elements(br, bc, profile_name)
    total_elems += len(ir.mat_left_states) * geometry["left_mat_state_elements"]
    total_elems += len(ir.mat_right_states) * geometry["right_mat_state_elements"]
    return total_elems * _DSL_STATE_BYTES / (1024 ** 2)


def _write_optimizer_files(compile_result, dsl_name: str, exp_dir: str = None):
    """写 DSL optimizer 和 config 文件。
    若 exp_dir 不为 None，写独立文件（避免并行评估时文件冲突）；
    否则退回到共享的 current_dsl_opt.py。
    返回 (opt_path, cfg_path)。
    """
    hparams = compile_result.hparams or {}

    if exp_dir:
        opt_path = os.path.join(exp_dir, "dsl_opt.py")
        cfg_path = os.path.join(exp_dir, "dsl_config.py")
    else:
        opt_path = os.path.join(_WORK_DIR, "current_dsl_opt.py")
        cfg_path = os.path.join(_WORK_DIR, "current_dsl_config.py")

    with open(opt_path, "w") as f:
        f.write(compile_result.python_code)

    matrix_lr    = hparams.get("lr", hparams.get("learning_rate", 0.02))
    weight_decay = hparams.get("wd", hparams.get("weight_decay", 0.1))
    with open(cfg_path, "w") as f:
        f.write(f"# Auto-generated by openevolve evaluator\n")
        f.write(f"DSL_NAME     = {repr(dsl_name)}\n")
        f.write(f"MATRIX_LR    = {matrix_lr!r}\n")
        f.write(f"WEIGHT_DECAY = {weight_decay!r}\n")
        f.write(f"HPARAMS      = {json.dumps(hparams)}\n")

    return opt_path, cfg_path


def _metric_to_float(metrics: dict, key: str, default: float = 0.0) -> float:
    try:
        return float(metrics.get(key, default))
    except (TypeError, ValueError):
        return default


def _effective_val_bpb(stage_results: list[dict], stage_cfgs: list[dict]) -> float:
    if not stage_results:
        return 9.9
    last_val = float(stage_results[-1]["val_bpb"])
    completed_names = {stage["stage_name"] for stage in stage_results}
    remaining_weight = 0.0
    for cfg in stage_cfgs:
        if cfg["name"] not in completed_names:
            remaining_weight += float(cfg.get("score_weight", 0.0))
    return last_val + 2.5 * remaining_weight


def _aggregate_cross_scale_score(stage_results: list[dict], stage_cfgs: list[dict]) -> float:
    stage_by_name = {stage["stage_name"]: stage for stage in stage_results}
    score = 0.0
    for cfg in stage_cfgs:
        stage = stage_by_name.get(cfg["name"])
        if not stage:
            continue
        score += float(cfg.get("score_weight", 0.0)) * max(0.0, 2.5 - float(stage["val_bpb"]))
    return score


def _summarize_stage_results(stage_results: list[dict], stage_cfgs: list[dict]) -> dict:
    result = {
        "completed_stages": float(len(stage_results)),
        "target_stages": float(len(stage_cfgs)),
        "cross_scale_score": _aggregate_cross_scale_score(stage_results, stage_cfgs),
        "effective_val_bpb": _effective_val_bpb(stage_results, stage_cfgs),
    }
    if stage_results:
        result["last_completed_val_bpb"] = float(stage_results[-1]["val_bpb"])
        result["last_model_profile"] = stage_results[-1]["model_profile"]
        result["training_seconds"] = sum(float(stage.get("training_seconds", 0.0)) for stage in stage_results)
        result["total_seconds"] = sum(float(stage.get("total_seconds", 0.0)) for stage in stage_results)
        result["total_tokens_M"] = sum(float(stage.get("total_tokens_M", 0.0)) for stage in stage_results)
        result["num_steps"] = sum(float(stage.get("num_steps", 0.0)) for stage in stage_results)
        result["target_steps"] = sum(float(stage.get("target_steps", 0.0)) for stage in stage_results)
        result["peak_vram_mb"] = max(float(stage.get("peak_vram_mb", 0.0)) for stage in stage_results)
        result["mfu_percent"] = (
            sum(float(stage.get("mfu_percent", 0.0)) for stage in stage_results) / len(stage_results)
        )
    else:
        result["last_completed_val_bpb"] = 9.9
        result["training_seconds"] = 0.0
        result["total_seconds"] = 0.0
        result["total_tokens_M"] = 0.0
        result["num_steps"] = 0.0
        result["target_steps"] = 0.0
        result["peak_vram_mb"] = 0.0
        result["mfu_percent"] = 0.0
        result["last_model_profile"] = ""

    stage_by_name = {stage["stage_name"]: stage for stage in stage_results}
    for cfg in stage_cfgs:
        prefix = cfg["name"]
        stage = stage_by_name.get(prefix)
        if stage:
            result[f"{prefix}_completed"] = 1.0
            result[f"{prefix}_val_bpb"] = float(stage["val_bpb"])
            result[f"{prefix}_training_seconds"] = float(stage.get("training_seconds", 0.0))
            result[f"{prefix}_num_steps"] = float(stage.get("num_steps", 0.0))
            result[f"{prefix}_peak_vram_mb"] = float(stage.get("peak_vram_mb", 0.0))
        else:
            result[f"{prefix}_completed"] = 0.0
    return result


def _run_training(
    exp_dir: str,
    dsl_name: str,
    model_profile: str,
    num_steps: int,
    stage_name: str,
    timeout_seconds: int,
    opt_path: str = None,
    cfg_path: str = None,
) -> tuple[dict | None, str]:
    """
    运行 train_dsl.py，解析 stdout 返回 (metrics_dict, raw_output)。
    metrics_dict 为 None 表示训练失败。
    opt_path / cfg_path 若指定，通过环境变量传给 train_dsl.py（并行安全）。
    从 GPU 池中动态抢占一块空闲 GPU，训练结束后自动释放。
    """
    train_script = os.path.join(_WORK_DIR, "trainers", "train_dsl.py")

    # 从 GPU 池中获取一块空闲 GPU（若未配置池则退化为单卡模式）
    train_gpu, lock_fd = _acquire_gpu()

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = train_gpu
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["AR_MODEL_PROFILE"] = model_profile
    env["AR_NUM_STEPS"] = str(int(num_steps))
    env["AR_STAGE_NAME"] = stage_name
    if opt_path:
        env["DSL_OPT_PATH"] = opt_path
    if cfg_path:
        env["DSL_CFG_PATH"] = cfg_path

    log_path = os.path.join(exp_dir, f"train_{stage_name}.log")

    try:
        proc = subprocess.run(
            ["uv", "run", train_script],
            capture_output=True,
            text=True,
            timeout=int(timeout_seconds),
            cwd=_WORK_DIR,
            env=env,
        )
    except subprocess.TimeoutExpired:
        return None, f"Training timed out after {timeout_seconds} seconds"
    except Exception as e:
        return None, f"Training subprocess error: {e}"
    finally:
        _release_gpu(lock_fd)

    raw_output = proc.stdout + "\n" + proc.stderr

    os.makedirs(exp_dir, exist_ok=True)
    with open(log_path, "w") as f:
        f.write(raw_output)

    # 检查 FAIL 信号
    if "FAIL" in proc.stdout or proc.returncode != 0:
        return None, f"Training failed (exit {proc.returncode}):\n{raw_output[-2000:]}"

    # 解析 key: value 行（在 "---" 分隔符之后）
    metrics = {}
    in_results = False
    for line in proc.stdout.splitlines():
        if line.strip() == "---":
            in_results = True
            continue
        if in_results:
            m = re.match(r"^(\w+):\s+(.+)$", line.strip())
            if m:
                metrics[m.group(1)] = m.group(2).strip()

    if "val_bpb" not in metrics:
        return None, f"val_bpb not found in output:\n{proc.stdout[-2000:]}"

    metrics["model_profile"] = metrics.get("model_profile", model_profile)
    metrics["target_steps"] = metrics.get("target_steps", str(num_steps))
    metrics["stage_name"] = stage_name
    return metrics, raw_output


def evaluate(program_path: str):
    """
    OpenEvolve 评估入口。
    返回 dict（必须包含 combined_score）。
    """
    # 避免循环导入——在函数内部导入
    try:
        from openevolve.evaluation_result import EvaluationResult
        _has_oe = True
    except ImportError:
        _has_oe = False

    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    dsl_name = f"oe_{ts}_{os.getpid()}"
    exp_dir = os.path.join(_WORK_DIR, "experiments", dsl_name)
    os.makedirs(exp_dir, exist_ok=True)

    artifacts: dict = {}

    # ── Step 1: 提取 DSL ────────────────────────────────────────────────────
    dsl_text, err = _extract_dsl(program_path)
    if err:
        artifacts["error"] = err
        result = {"combined_score": 0.0, "val_bpb": 9.9, "opt_state_mem_mb": 0.0}
        return (
            EvaluationResult(metrics=result, artifacts=artifacts)
            if _has_oe else result
        )

    prepared_dsl_text, dsl_meta, err = _prepare_dsl_for_evaluation(dsl_text)
    if err:
        artifacts["dsl_extension_error"] = err
        artifacts["dsl_text"] = dsl_text
        artifacts.update(dsl_meta)
        result = {"combined_score": 0.0, "val_bpb": 9.9, "opt_state_mem_mb": 0.0}
        return (
            EvaluationResult(metrics=result, artifacts=artifacts)
            if _has_oe else result
        )

    # 保存 DSL 原文
    with open(os.path.join(exp_dir, "optimizer.dsl"), "w") as f:
        f.write(dsl_text)
    if prepared_dsl_text != dsl_text:
        with open(os.path.join(exp_dir, "optimizer_resolved.dsl"), "w") as f:
            f.write(prepared_dsl_text)
    import shutil
    shutil.copy(program_path, os.path.join(exp_dir, "program.py"))

    # ── Step 1.5: exact DSL cache ──────────────────────────────────────────
    cache_key = _dsl_cache_key(prepared_dsl_text)
    cache_json_path, cache_lock_path = _cache_paths(cache_key)
    cache_lock_fd = os.open(cache_lock_path, os.O_CREAT | os.O_RDWR, 0o644)
    fcntl.flock(cache_lock_fd, fcntl.LOCK_EX)

    try:
        if os.path.exists(cache_json_path):
            with open(cache_json_path, "r") as f:
                cached = json.load(f)

            cached_result = dict(cached.get("metrics", {}))
            cached_artifacts = dict(cached.get("artifacts", {}))
            cached_artifacts["cache_hit"] = cache_key

            with open(os.path.join(exp_dir, "result.json"), "w") as f:
                json.dump(cached_result, f, indent=2)
            with open(os.path.join(exp_dir, "cache_hit.json"), "w") as f:
                json.dump({"cache_key": cache_key, "source": cache_json_path}, f, indent=2)

            result_obj = (
                EvaluationResult(metrics=cached_result, artifacts=cached_artifacts)
                if _has_oe else cached_result
            )
            return result_obj

        # ── Step 2: 编译 DSL ────────────────────────────────────────────────
        compile_result, err = _compile_dsl(prepared_dsl_text)
        if err:
            artifacts["compile_error"] = err
            artifacts["dsl_text"] = dsl_text
            artifacts["resolved_dsl_text"] = prepared_dsl_text
            artifacts.update(dsl_meta)
            result = {"combined_score": 0.0, "val_bpb": 9.9, "opt_state_mem_mb": 0.0}
            with open(cache_json_path, "w") as f:
                json.dump({"metrics": result, "artifacts": artifacts}, f, indent=2)
            return (
                EvaluationResult(metrics=result, artifacts=artifacts)
                if _has_oe else result
            )

        # 保存生成的 PyTorch 代码
        with open(os.path.join(exp_dir, "compiled_opt.py"), "w") as f:
            f.write(compile_result.python_code)

        # ── Step 3: 统计状态数 → 估算显存 ──────────────────────────────────
        n_states = _count_states(compile_result)
        multiscale_cfg = _get_multiscale_config()
        stage_cfgs = list(multiscale_cfg.get("stages", []))
        target_profile_for_mem = multiscale_cfg.get("target_profile_for_mem", "gpt2_514p3m")
        opt_state_mem_mb = _estimate_state_memory_mb(compile_result, target_profile_for_mem)

        # ── Step 4: 写优化器文件（写到 exp_dir 下，避免并行冲突）──────────────
        opt_path, cfg_path = _write_optimizer_files(compile_result, dsl_name, exp_dir)

        # ── Step 5: 多 stage 固定-step 训练 ────────────────────────────────
        stage_results = []
        training_failed = False
        failure_stage = None
        failure_reason = None

        for stage_cfg in stage_cfgs:
            stage_name = stage_cfg["name"]
            model_profile = stage_cfg["model_profile"]
            num_steps = int(stage_cfg["num_steps"])
            timeout_seconds = int(stage_cfg.get("timeout_seconds", 1200))
            metrics_raw, raw_output = _run_training(
                exp_dir,
                dsl_name,
                model_profile=model_profile,
                num_steps=num_steps,
                stage_name=stage_name,
                timeout_seconds=timeout_seconds,
                opt_path=opt_path,
                cfg_path=cfg_path,
            )
            artifacts[f"{stage_name}_training_tail"] = raw_output[-1500:]

            if metrics_raw is None:
                training_failed = True
                failure_stage = stage_name
                failure_reason = raw_output[-3000:]
                artifacts["training_error"] = failure_reason
                artifacts["failed_stage"] = stage_name
                break

            stage_result = {
                "stage_name": stage_name,
                "model_profile": str(metrics_raw.get("model_profile", model_profile)),
                "val_bpb": _metric_to_float(metrics_raw, "val_bpb", 9.9),
                "training_seconds": _metric_to_float(metrics_raw, "training_seconds", 0.0),
                "total_seconds": _metric_to_float(metrics_raw, "total_seconds", 0.0),
                "mfu_percent": _metric_to_float(metrics_raw, "mfu_percent", 0.0),
                "total_tokens_M": _metric_to_float(metrics_raw, "total_tokens_M", 0.0),
                "target_steps": _metric_to_float(metrics_raw, "target_steps", float(num_steps)),
                "num_steps": _metric_to_float(metrics_raw, "num_steps", 0.0),
                "peak_vram_mb": _metric_to_float(metrics_raw, "peak_vram_mb", 0.0),
                "num_params_M": _metric_to_float(metrics_raw, "num_params_M", 0.0),
                "depth": _metric_to_float(metrics_raw, "depth", 0.0),
            }
            stage_results.append(stage_result)

            promote_threshold = stage_cfg.get("promote_max_val_bpb")
            if promote_threshold is not None and stage_result["val_bpb"] > float(promote_threshold):
                artifacts[f"{stage_name}_promotion_stop"] = (
                    f"val_bpb={stage_result['val_bpb']:.6f} > promote_max_val_bpb={float(promote_threshold):.6f}"
                )
                break

        # ── Step 6: 组装跨尺度指标 ────────────────────────────────────────
        summary = _summarize_stage_results(stage_results, stage_cfgs)
        combined_score = float(summary["cross_scale_score"])
        val_bpb = float(summary["effective_val_bpb"])

        result = {
            "combined_score": combined_score,
            "cross_scale_score": combined_score,
            "val_bpb": val_bpb,
            "last_completed_val_bpb": float(summary.get("last_completed_val_bpb", 9.9)),
            "opt_state_mem_mb": opt_state_mem_mb,
            "n_states": float(n_states),
            "training_seconds": float(summary.get("training_seconds", 0.0)),
            "total_seconds": float(summary.get("total_seconds", 0.0)),
            "mfu_percent": float(summary.get("mfu_percent", 0.0)),
            "total_tokens_M": float(summary.get("total_tokens_M", 0.0)),
            "target_steps": float(summary.get("target_steps", 0.0)),
            "num_steps": float(summary.get("num_steps", 0.0)),
            "peak_vram_mb": float(summary.get("peak_vram_mb", 0.0)),
            "completed_stages": float(summary.get("completed_stages", 0.0)),
            "target_stages": float(summary.get("target_stages", 0.0)),
            "last_model_profile": summary.get("last_model_profile", ""),
            "target_profile_for_mem": target_profile_for_mem,
            "stage_results": stage_results,
        }
        for key, value in summary.items():
            if key not in result:
                result[key] = value
        if training_failed:
            result["failed_stage"] = failure_stage
        if stage_results and len(stage_results) == len(stage_cfgs):
            result["final_stage_val_bpb"] = float(stage_results[-1]["val_bpb"])
        else:
            result["final_stage_val_bpb"] = 9.9

        # 保存 JSON 结果
        with open(os.path.join(exp_dir, "result.json"), "w") as f:
            json.dump(result, f, indent=2)

        artifacts["dsl_text"] = dsl_text
        artifacts["resolved_dsl_text"] = prepared_dsl_text
        artifacts.update(dsl_meta)
        if failure_reason:
            artifacts["training_error"] = failure_reason

        with open(cache_json_path, "w") as f:
            json.dump({"metrics": result, "artifacts": artifacts}, f, indent=2)

        print(
            f"[evaluator] {dsl_name}  val_bpb={val_bpb:.4f}  "
            f"score={combined_score:.4f}  stages={int(summary['completed_stages'])}/{len(stage_cfgs)}  "
            f"n_states={n_states}  mem={opt_state_mem_mb:.0f}MB"
        )

        return (
            EvaluationResult(metrics=result, artifacts=artifacts)
            if _has_oe else result
        )
    finally:
        try:
            fcntl.flock(cache_lock_fd, fcntl.LOCK_UN)
        finally:
            os.close(cache_lock_fd)


def load_cached_result(program_path: str):
    """
    Fast path for OpenEvolve startup:
    return cached metrics/artifacts for an exact DSL match if present,
    otherwise return None so the caller can fall back to full evaluation.
    """
    try:
        from openevolve.evaluation_result import EvaluationResult
        _has_oe = True
    except ImportError:
        _has_oe = False

    dsl_text, err = _extract_dsl(program_path)
    if err:
        return None

    prepared_dsl_text, _dsl_meta, err = _prepare_dsl_for_evaluation(dsl_text)
    if err:
        return None

    cached_payload, _cache_key, _cache_json_path = _load_cached_payload(prepared_dsl_text)
    if cached_payload is None:
        return None

    if _has_oe:
        return EvaluationResult(
            metrics=cached_payload["metrics"],
            artifacts=cached_payload["artifacts"],
        )
    return cached_payload["metrics"]


# ── 本地调试入口 ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(_EVAL_DIR, "initial_program.py")
    print(f"Evaluating: {path}")
    r = evaluate(path)
    print("Result:", r)
