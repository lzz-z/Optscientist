"""
Train a nanochat depth-21 base model with a DSL-compiled optimizer on GPUs 0,1,2,3.

Features:
- Auto-launches `torchrun` when started as a normal Python script
- Uses nanochat's tokenizer, GPT model, dataloader, and bpb evaluation
- Uses a compiled DSL optimizer for transformer block matrix parameters
- Uses AdamW for embeddings / lm_head / scalar params
- Records OpenEvolve-style metrics such as bpb, optimizer-state memory, peak VRAM
- After training, launches `python gpu_run.py 0,1,2,3` in the background to keep GPUs busy
"""

from __future__ import annotations

import argparse
import gc
import importlib.util as _ilutil
import json
import math
import os
import re
import subprocess
import sys
import time
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP


AUTORESEARCH_DIR = Path(__file__).resolve().parents[1]
if str(AUTORESEARCH_DIR) not in sys.path:
    sys.path.insert(0, str(AUTORESEARCH_DIR))

from runtime.repo_paths import DSL_COMPILER_DIR as DSL_DIR, GPU_RUN_PATH, NANOCHAT_DIR, ensure_sys_path

ensure_sys_path(AUTORESEARCH_DIR, NANOCHAT_DIR, DSL_DIR)

from DSL_compiler import compile_dsl_to_torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train nanochat d21 with a DSL optimizer")
    parser.add_argument("--dsl-path", type=str, required=True, help="Path to .dsl or wrapper .py containing DSL = '''...'''")
    parser.add_argument("--output-dir", type=str, default="", help="Where to write artifacts/results")
    parser.add_argument("--gpus", type=str, default="0,1,2,3", help="GPU ids for torchrun and gpu_run keepalive")
    parser.add_argument("--resource-env", type=str, default="autoresearch", choices=["autoresearch", "nanochat"], help="Tokenizer/data/eval environment to reuse")
    parser.add_argument("--model-vocab-size", type=int, default=32768, help="Model embedding/lm_head vocab size. Keep 32768 to stay close to original nanochat d21 scale even when reusing autoresearch tokenizer.")
    parser.add_argument("--depth", type=int, default=21, help="nanochat depth (default: 21)")
    parser.add_argument("--aspect-ratio", type=int, default=64)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--window-pattern", type=str, default="SSSL")
    parser.add_argument("--device-batch-size", type=int, default=4)
    parser.add_argument("--total-batch-size", type=int, default=2**19)
    parser.add_argument("--num-iterations", type=int, default=300)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-tokens", type=int, default=40 * 524288)
    parser.add_argument("--embedding-lr", type=float, default=0.3)
    parser.add_argument("--unembedding-lr", type=float, default=0.004)
    parser.add_argument("--scalar-lr", type=float, default=0.5)
    parser.add_argument("--adam-beta1", type=float, default=0.8)
    parser.add_argument("--adam-beta2", type=float, default=0.95)
    parser.add_argument("--dsl-default-lr", type=float, default=0.02)
    parser.add_argument("--dsl-default-wd", type=float, default=0.1)
    parser.add_argument("--warmup-ratio", type=float, default=0.0)
    parser.add_argument("--warmdown-ratio", type=float, default=0.5)
    parser.add_argument("--final-lr-frac", type=float, default=0.0)
    parser.add_argument("--compile-model", action="store_true", help="Compile the model before wrapping with DDP")
    parser.add_argument("--skip-keepalive", action="store_true", help="Do not launch gpu_run.py after training")
    parser.add_argument("--keepalive-gpus", type=str, default="", help="GPU list for gpu_run.py (defaults to --gpus)")
    parser.add_argument("--_launched_ddp", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args()


def _load_module(name: str, path: Path):
    spec = _ilutil.spec_from_file_location(name, path)
    mod = _ilutil.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _extract_dsl_from_wrapper(program_path: Path) -> str:
    content = program_path.read_text()
    for quote in ['"""', "'''"]:
        pattern = rf'^DSL\s*=\s*{re.escape(quote)}(.*?){re.escape(quote)}'
        m = re.search(pattern, content, re.DOTALL | re.MULTILINE)
        if m:
            return m.group(1).strip()
    raise ValueError(f"Cannot find DSL string in wrapper file: {program_path}")


def load_dsl_text(path: Path) -> str:
    if path.suffix == ".dsl":
        return path.read_text().strip()
    if path.suffix == ".py":
        return _extract_dsl_from_wrapper(path)
    raise ValueError(f"Unsupported DSL input file: {path}")


def canonicalize_dsl(dsl_text: str) -> str:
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


def resolve_block_size_token(token: str, hparams: dict[str, float]) -> int:
    token = str(token).strip()
    try:
        return max(1, int(float(token)))
    except ValueError:
        pass
    if token in hparams:
        return max(1, int(float(hparams[token])))
    return 1


def count_states(compile_result) -> int:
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


def estimate_state_memory_mb(compile_result, matrix_params: list[torch.nn.Parameter]) -> float:
    ir = compile_result.ir
    hparams = compile_result.hparams or {}
    total_elems = 0

    for p in matrix_params:
        rows, cols = p.shape[-2], p.shape[-1]
        total_elems += len(ir.init_states) * p.numel()
        total_elems += len(getattr(ir, "scalar_states", []))
        total_elems += len(getattr(ir, "row_states", [])) * rows
        total_elems += len(getattr(ir, "col_states", [])) * cols
        total_elems += len(ir.mat_left_states) * rows * rows
        total_elems += len(ir.mat_right_states) * cols * cols
        for _, br_token, bc_token in getattr(ir, "block_states", []):
            br = resolve_block_size_token(br_token, hparams)
            bc = resolve_block_size_token(bc_token, hparams)
            total_elems += ((rows + br - 1) // br) * ((cols + bc - 1) // bc)

    total_elems += len(getattr(ir, "global_scalar_states", []))
    return total_elems * 4 / (1024 ** 2)


@torch.compile(dynamic=False, fullgraph=True)
def adamw_step_fused(p, grad, exp_avg, exp_avg_sq, step_t, lr_t, beta1_t, beta2_t, eps_t, wd_t):
    p.mul_(1 - lr_t * wd_t)
    exp_avg.lerp_(grad, 1 - beta1_t)
    exp_avg_sq.lerp_(grad.square(), 1 - beta2_t)
    bias1 = 1 - beta1_t ** step_t
    bias2 = 1 - beta2_t ** step_t
    denom = (exp_avg_sq / bias2).sqrt() + eps_t
    step_size = lr_t / bias1
    p.add_(exp_avg / denom, alpha=-step_size)


class AdamWOptimizer(torch.optim.Optimizer):
    def __init__(self, param_groups):
        super().__init__(param_groups, defaults={})
        self._step_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._lr_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._beta1_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._beta2_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._eps_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._wd_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                state["step"] += 1
                self._step_t.fill_(state["step"])
                self._lr_t.fill_(group["lr"])
                self._beta1_t.fill_(group["betas"][0])
                self._beta2_t.fill_(group["betas"][1])
                self._eps_t.fill_(group["eps"])
                self._wd_t.fill_(group.get("weight_decay", 0.0))
                adamw_step_fused(
                    p,
                    p.grad,
                    state["exp_avg"],
                    state["exp_avg_sq"],
                    self._step_t,
                    self._lr_t,
                    self._beta1_t,
                    self._beta2_t,
                    self._eps_t,
                    self._wd_t,
                )


def maybe_self_launch_ddp(args: argparse.Namespace) -> None:
    if args._launched_ddp or "RANK" in os.environ:
        return
    gpu_ids = [g.strip() for g in args.gpus.split(",") if g.strip()]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ",".join(gpu_ids)
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        f"--nproc_per_node={len(gpu_ids)}",
        str(Path(__file__).resolve()),
        *sys.argv[1:],
        "--_launched_ddp",
    ]
    result = subprocess.run(cmd, env=env)
    raise SystemExit(result.returncode)


def build_output_dir(args: argparse.Namespace, rank: int) -> Path:
    if args.output_dir:
        out = Path(args.output_dir)
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        stem = Path(args.dsl_path).stem
        out = AUTORESEARCH_DIR / "nanochat_dsl_runs" / f"d21_{stem}_{ts}"
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
    if dist.is_initialized():
        dist.barrier()
    return out


def compile_and_materialize_dsl(args: argparse.Namespace, output_dir: Path, rank: int):
    dsl_path = Path(args.dsl_path)
    compiled_path = output_dir / "compiled_opt.py"
    cfg_path = output_dir / "dsl_config.py"
    saved_dsl_path = output_dir / "optimizer.dsl"

    if rank == 0:
        dsl_text = load_dsl_text(dsl_path)
        compile_result = compile_dsl_to_torch(dsl_text, "CompiledOptimizer")
        if not compile_result.ok:
            raise RuntimeError("\n".join(compile_result.errors))
        saved_dsl_path.write_text(dsl_text)
        compiled_path.write_text(compile_result.python_code)
        hparams = compile_result.hparams or {}
        matrix_lr = float(hparams.get("lr", args.dsl_default_lr))
        weight_decay = float(hparams.get("wd", args.dsl_default_wd))
        dsl_name = dsl_path.stem
        cfg_path.write_text(
            "\n".join(
                [
                    f"MATRIX_LR = {matrix_lr!r}",
                    f"WEIGHT_DECAY = {weight_decay!r}",
                    f"DSL_NAME = {dsl_name!r}",
                    "",
                ]
            )
        )
        meta = {
            "dsl_source_path": str(dsl_path.resolve()),
            "canonical_dsl": canonicalize_dsl(dsl_text),
            "n_states": count_states(compile_result),
            "dsl_hparams": hparams,
        }
        (output_dir / "compile_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    if dist.is_initialized():
        dist.barrier()

    compile_result = compile_dsl_to_torch(saved_dsl_path.read_text(), "CompiledOptimizer")
    if not compile_result.ok:
        raise RuntimeError("\n".join(compile_result.errors))
    dsl_cfg = _load_module("dsl_cfg_runtime", cfg_path)
    dsl_mod = _load_module(f"compiled_opt_rank{rank}", compiled_path)
    return compile_result, dsl_cfg, dsl_mod.CompiledOptimizer


def reduce_scalar(value: float, device: torch.device, op=dist.ReduceOp.AVG) -> float:
    if not dist.is_initialized():
        return value
    t = torch.tensor(float(value), device=device, dtype=torch.float32)
    dist.all_reduce(t, op=op)
    return float(t.item())


def build_autoresearch_distributed_loader(tokenizer, batch_size: int, seq_len: int, split: str, device: torch.device, buffer_size: int = 1000):
    import pyarrow.parquet as pq
    from prepare import DATA_DIR, VAL_FILENAME

    ddp_rank = dist.get_rank() if dist.is_initialized() else 0
    ddp_world_size = dist.get_world_size() if dist.is_initialized() else 1

    parquet_paths = sorted(
        str(p) for p in Path(DATA_DIR).glob("*.parquet") if not str(p).endswith(".tmp")
    )
    if not parquet_paths:
        raise FileNotFoundError(
            f"No autoresearch parquet shards found in {DATA_DIR}. "
            "Please prepare autoresearch data first."
        )
    val_path = os.path.join(DATA_DIR, VAL_FILENAME)
    parquet_paths = [p for p in parquet_paths if p != val_path] if split == "train" else [val_path]

    row_capacity = seq_len + 1
    bos_token = tokenizer.get_bos_token_id()
    doc_buffer = []
    epoch = 1

    def document_batches():
        nonlocal epoch
        while True:
            for filepath in parquet_paths:
                pf = pq.ParquetFile(filepath)
                for rg_idx in range(ddp_rank, pf.num_row_groups, ddp_world_size):
                    rg = pf.read_row_group(rg_idx)
                    batch = rg.column("text").to_pylist()
                    for i in range(0, len(batch), 128):
                        yield batch[i:i + 128], epoch
            epoch += 1

    batches = document_batches()

    def refill_buffer():
        nonlocal epoch
        doc_batch, epoch = next(batches)
        token_lists = tokenizer.encode(doc_batch, prepend=bos_token)
        doc_buffer.extend(token_lists)

    row_buffer = torch.empty((batch_size, row_capacity), dtype=torch.long)
    cpu_buffer = torch.empty(2 * batch_size * seq_len, dtype=torch.long, pin_memory=True)
    gpu_buffer = torch.empty(2 * batch_size * seq_len, dtype=torch.long, device=device)
    cpu_inputs = cpu_buffer[:batch_size * seq_len].view(batch_size, seq_len)
    cpu_targets = cpu_buffer[batch_size * seq_len:].view(batch_size, seq_len)
    inputs = gpu_buffer[:batch_size * seq_len].view(batch_size, seq_len)
    targets = gpu_buffer[batch_size * seq_len:].view(batch_size, seq_len)

    while True:
        for row_idx in range(batch_size):
            pos = 0
            while pos < row_capacity:
                while len(doc_buffer) < buffer_size:
                    refill_buffer()

                remaining = row_capacity - pos
                best_idx = -1
                best_len = 0
                for i, doc in enumerate(doc_buffer):
                    doc_len = len(doc)
                    if doc_len <= remaining and doc_len > best_len:
                        best_idx = i
                        best_len = doc_len

                if best_idx >= 0:
                    doc = doc_buffer.pop(best_idx)
                    row_buffer[row_idx, pos:pos + len(doc)] = torch.tensor(doc, dtype=torch.long)
                    pos += len(doc)
                else:
                    shortest_idx = min(range(len(doc_buffer)), key=lambda i: len(doc_buffer[i]))
                    doc = doc_buffer.pop(shortest_idx)
                    row_buffer[row_idx, pos:pos + remaining] = torch.tensor(doc[:remaining], dtype=torch.long)
                    pos += remaining

        cpu_inputs.copy_(row_buffer[:, :-1])
        cpu_targets.copy_(row_buffer[:, 1:])
        gpu_buffer.copy_(cpu_buffer, non_blocking=True)
        yield inputs, targets, {"epoch": epoch}


@torch.no_grad()
def evaluate_bpb_autoresearch(model, tokenizer, batch_size: int, seq_len: int, eval_tokens: int, device: torch.device) -> float:
    from prepare import get_token_bytes

    token_bytes = get_token_bytes(device=device)
    val_loader = build_autoresearch_distributed_loader(tokenizer, batch_size, seq_len, "val", device)
    steps = eval_tokens // (batch_size * seq_len * (dist.get_world_size() if dist.is_initialized() else 1))
    total_nats = torch.tensor(0.0, dtype=torch.float32, device=device)
    total_bytes = torch.tensor(0, dtype=torch.int64, device=device)
    for _ in range(steps):
        x, y, _ = next(val_loader)
        loss_flat = model(x, y, loss_reduction="none").view(-1)
        y_flat = y.view(-1)
        nbytes = token_bytes[y_flat]
        mask = nbytes > 0
        total_nats += (loss_flat * mask).sum()
        total_bytes += nbytes.sum()
    if dist.is_initialized():
        dist.all_reduce(total_nats, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_bytes, op=dist.ReduceOp.SUM)
    return float(total_nats.item() / (math.log(2) * max(1, total_bytes.item())))


def main() -> None:
    args = parse_args()
    maybe_self_launch_ddp(args)

    from nanochat.common import compute_cleanup, compute_init, get_peak_flops, print0
    from nanochat.gpt import GPT, GPTConfig

    t_start = time.time()
    ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init("cuda")
    master_process = ddp_rank == 0
    autocast_ctx = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    synchronize = torch.cuda.synchronize

    output_dir = build_output_dir(args, ddp_rank)
    compile_result, dsl_cfg, CompiledOptimizer = compile_and_materialize_dsl(args, output_dir, ddp_rank)

    if args.resource_env == "autoresearch":
        from prepare import Tokenizer as ARTokenizer

        tokenizer = ARTokenizer.from_directory()
        train_loader = build_autoresearch_distributed_loader(
            tokenizer, args.device_batch_size, args.max_seq_len, "train", device
        )
        x, y, dataloader_state = next(train_loader)

        def run_eval(eval_model):
            return evaluate_bpb_autoresearch(
                eval_model, tokenizer, args.device_batch_size, args.max_seq_len, args.eval_tokens, device
            )
    else:
        from nanochat.dataloader import tokenizing_distributed_data_loader_with_state_bos_bestfit
        from nanochat.loss_eval import evaluate_bpb as nanochat_evaluate_bpb
        from nanochat.tokenizer import get_token_bytes, get_tokenizer

        tokenizer = get_tokenizer()
        _ = get_token_bytes(device=device)
        train_loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
            tokenizer,
            args.device_batch_size,
            args.max_seq_len,
            split="train",
            device=device,
            resume_state_dict=None,
        )
        x, y, dataloader_state = next(train_loader)

        def run_eval(eval_model):
            from nanochat.dataloader import tokenizing_distributed_data_loader_bos_bestfit

            val_loader = tokenizing_distributed_data_loader_bos_bestfit(
                tokenizer,
                args.device_batch_size,
                args.max_seq_len,
                split="val",
                device=device,
            )
            eval_steps = args.eval_tokens // (args.device_batch_size * args.max_seq_len * ddp_world_size)
            token_bytes = get_token_bytes(device=device)
            return nanochat_evaluate_bpb(eval_model, val_loader, eval_steps, token_bytes)

    tokenizer_vocab_size = tokenizer.get_vocab_size()
    model_vocab_size = int(args.model_vocab_size)
    if model_vocab_size < tokenizer_vocab_size:
        raise ValueError(
            f"model_vocab_size ({model_vocab_size}) must be >= tokenizer_vocab_size ({tokenizer_vocab_size})"
        )

    base_dim = args.depth * args.aspect_ratio
    model_dim = ((base_dim + args.head_dim - 1) // args.head_dim) * args.head_dim
    num_heads = model_dim // args.head_dim
    config = GPTConfig(
        sequence_len=args.max_seq_len,
        vocab_size=model_vocab_size,
        n_layer=args.depth,
        n_head=num_heads,
        n_kv_head=num_heads,
        n_embd=model_dim,
        window_pattern=args.window_pattern,
    )

    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device=device)
    model.init_weights()
    orig_model = model

    if args.compile_model:
        model = torch.compile(model, dynamic=False)

    if ddp:
        model = DDP(
            model,
            device_ids=[ddp_local_rank],
            broadcast_buffers=False,
            gradient_as_bucket_view=True,
            find_unused_parameters=False,
        )

    param_counts = orig_model.num_scaling_params()
    num_params = param_counts["total"]
    num_flops_per_token = orig_model.estimate_flops()
    gpu_peak_flops = get_peak_flops(torch.cuda.get_device_name(0))

    matrix_params = list(orig_model.transformer.h.parameters())
    opt_state_mem_mb = estimate_state_memory_mb(compile_result, matrix_params)
    n_states = count_states(compile_result)

    dmodel_lr_scale = (model_dim / 768) ** -0.5
    adamw_groups = [
        dict(params=list(orig_model.lm_head.parameters()), lr=args.unembedding_lr * dmodel_lr_scale, betas=(args.adam_beta1, args.adam_beta2), eps=1e-10, weight_decay=0.0),
        dict(params=list(orig_model.transformer.wte.parameters()), lr=args.embedding_lr * dmodel_lr_scale, betas=(args.adam_beta1, args.adam_beta2), eps=1e-10, weight_decay=0.0),
        dict(params=list(orig_model.value_embeds.parameters()), lr=args.embedding_lr * dmodel_lr_scale, betas=(args.adam_beta1, args.adam_beta2), eps=1e-10, weight_decay=0.0),
        dict(params=[orig_model.resid_lambdas], lr=args.scalar_lr * 0.01, betas=(args.adam_beta1, args.adam_beta2), eps=1e-10, weight_decay=0.0),
        dict(params=[orig_model.x0_lambdas], lr=args.scalar_lr, betas=(0.96, 0.95), eps=1e-10, weight_decay=0.0),
    ]
    adamw_opt = AdamWOptimizer(adamw_groups)
    dsl_opt = CompiledOptimizer(matrix_params, lr=float(dsl_cfg.MATRIX_LR), wd=float(dsl_cfg.WEIGHT_DECAY))
    for group in list(adamw_opt.param_groups) + list(dsl_opt.param_groups):
        group["initial_lr"] = group["lr"]

    tokens_per_fwdbwd = args.device_batch_size * args.max_seq_len
    world_tokens_per_fwdbwd = tokens_per_fwdbwd * ddp_world_size
    assert args.total_batch_size % world_tokens_per_fwdbwd == 0
    grad_accum_steps = args.total_batch_size // world_tokens_per_fwdbwd

    if master_process:
        run_meta = {
            "dsl_path": str(Path(args.dsl_path).resolve()),
            "gpus": args.gpus,
            "resource_env": args.resource_env,
            "world_size": ddp_world_size,
            "config": vars(args),
            "model_config": {
                "depth": args.depth,
                "aspect_ratio": args.aspect_ratio,
                "head_dim": args.head_dim,
                "model_dim": model_dim,
                "num_heads": num_heads,
                "sequence_len": args.max_seq_len,
                "window_pattern": args.window_pattern,
                "tokenizer_vocab_size": tokenizer_vocab_size,
                "model_vocab_size": model_vocab_size,
            },
            "parameter_counts": param_counts,
            "optimizer": {
                "dsl_name": str(getattr(dsl_cfg, "DSL_NAME", Path(args.dsl_path).stem)),
                "matrix_lr": float(dsl_cfg.MATRIX_LR),
                "weight_decay": float(dsl_cfg.WEIGHT_DECAY),
                "n_states": n_states,
                "opt_state_mem_mb": opt_state_mem_mb,
            },
        }
        (output_dir / "run_config.json").write_text(json.dumps(run_meta, indent=2, ensure_ascii=False))
        print0(f"[Run] output_dir={output_dir}")
        print0(f"[Run] DSL={run_meta['optimizer']['dsl_name']} | opt_state_mem_mb={opt_state_mem_mb:.2f}")
        print0(
            f"[Model] depth={args.depth} model_dim={model_dim} n_head={num_heads} "
            f"params={num_params/1e6:.1f}M tokenizer_vocab={tokenizer_vocab_size} model_vocab={model_vocab_size}"
        )
        print0(f"[Batch] total_batch_size={args.total_batch_size:,} device_batch_size={args.device_batch_size} grad_accum_steps={grad_accum_steps}")

    def get_lr_multiplier(it: int) -> float:
        warmup_iters = round(args.warmup_ratio * args.num_iterations)
        warmdown_iters = round(args.warmdown_ratio * args.num_iterations)
        if warmup_iters > 0 and it < warmup_iters:
            return (it + 1) / warmup_iters
        if warmdown_iters <= 0 or it <= args.num_iterations - warmdown_iters:
            return 1.0
        progress = (args.num_iterations - it) / warmdown_iters
        return progress * 1.0 + (1 - progress) * args.final_lr_frac

    smooth_train_loss = 0.0
    total_training_time = 0.0
    best_val_bpb = float("inf")
    last_val_bpb = float("inf")
    evaluations = []

    model.train()
    t_train_start = time.time()
    for step in range(args.num_iterations):
        synchronize()
        t0 = time.time()
        for micro_step in range(grad_accum_steps):
            sync_ctx = (
                model.no_sync()
                if ddp and micro_step < grad_accum_steps - 1
                else nullcontext()
            )
            with sync_ctx:
                with autocast_ctx:
                    loss = model(x, y)
                train_loss = loss.detach()
                (loss / grad_accum_steps).backward()
            x, y, dataloader_state = next(train_loader)

        lrm = get_lr_multiplier(step)
        for group in list(adamw_opt.param_groups) + list(dsl_opt.param_groups):
            group["lr"] = group["initial_lr"] * lrm

        adamw_opt.step()
        dsl_opt.step()
        model.zero_grad(set_to_none=True)

        synchronize()
        t1 = time.time()
        dt = t1 - t0
        if step > 10:
            total_training_time += dt

        train_loss_f = float(train_loss.item())
        train_loss_f = reduce_scalar(train_loss_f, device, op=dist.ReduceOp.AVG)
        ema_beta = 0.9
        smooth_train_loss = ema_beta * smooth_train_loss + (1 - ema_beta) * train_loss_f
        debiased_smooth_loss = smooth_train_loss / (1 - ema_beta ** (step + 1))
        tok_per_sec = int(args.total_batch_size / dt)
        mfu = 100 * num_flops_per_token * args.total_batch_size / dt / (gpu_peak_flops * ddp_world_size)

        if master_process:
            pct_done = 100 * (step + 1) / args.num_iterations
            print0(
                f"step {step:05d}/{args.num_iterations:05d} ({pct_done:.1f}%) | "
                f"loss: {debiased_smooth_loss:.6f} | lrm: {lrm:.2f} | "
                f"dt: {dt*1000:.0f}ms | tok/sec: {tok_per_sec:,} | "
                f"bf16_mfu: {mfu:.2f}% | epoch: {dataloader_state['epoch']}"
            )

        should_eval = args.eval_every > 0 and ((step + 1) % args.eval_every == 0 or (step + 1) == args.num_iterations)
        if should_eval:
            eval_model = model.module if ddp else model
            eval_model.eval()
            if ddp:
                dist.barrier()
            with autocast_ctx:
                val_bpb = run_eval(eval_model)
            last_val_bpb = float(val_bpb)
            best_val_bpb = min(best_val_bpb, last_val_bpb)
            evaluations.append({"step": step + 1, "val_bpb": last_val_bpb})
            if master_process:
                print0(f"[Eval] step={step + 1} val_bpb={last_val_bpb:.6f}")
            if ddp:
                dist.barrier()
            eval_model.train()

        if step == 0:
            gc.collect()
            gc.freeze()
            gc.disable()
        elif (step + 1) % 5000 == 0:
            gc.collect()

    synchronize()
    t_end = time.time()

    peak_vram_mb = torch.cuda.max_memory_allocated() / 1024 / 1024
    if dist.is_initialized():
        peak_tensor = torch.tensor(peak_vram_mb, device=device, dtype=torch.float32)
        dist.all_reduce(peak_tensor, op=dist.ReduceOp.MAX)
        peak_vram_mb = float(peak_tensor.item())

    total_tokens = args.total_batch_size * args.num_iterations
    steady_steps = max(0, args.num_iterations - 10)
    steady_state_mfu = 0.0
    if total_training_time > 0 and steady_steps > 0:
        steady_state_mfu = (
            100
            * num_flops_per_token
            * args.total_batch_size
            * steady_steps
            / total_training_time
            / (gpu_peak_flops * ddp_world_size)
        )

    result = {
        "dsl_name": str(getattr(dsl_cfg, "DSL_NAME", Path(args.dsl_path).stem)),
        "dsl_path": str(Path(args.dsl_path).resolve()),
        "model_name": "nanochat_d21",
        "val_bpb": last_val_bpb,
        "best_val_bpb": best_val_bpb,
        "opt_state_mem_mb": opt_state_mem_mb,
        "n_states": n_states,
        "peak_vram_mb": peak_vram_mb,
        "mfu_percent": steady_state_mfu,
        "total_tokens_M": total_tokens / 1e6,
        "training_seconds": total_training_time,
        "total_seconds": t_end - t_start,
        "target_steps": args.num_iterations,
        "num_steps": args.num_iterations,
        "num_params_M": num_params / 1e6,
        "depth": args.depth,
        "model_dim": model_dim,
        "num_heads": num_heads,
        "tokenizer_vocab_size": tokenizer_vocab_size,
        "model_vocab_size": model_vocab_size,
        "world_size": ddp_world_size,
        "device_batch_size": args.device_batch_size,
        "total_batch_size": args.total_batch_size,
        "grad_accum_steps": grad_accum_steps,
        "window_pattern": args.window_pattern,
        "eval_tokens": args.eval_tokens,
        "matrix_lr": float(dsl_cfg.MATRIX_LR),
        "weight_decay": float(dsl_cfg.WEIGHT_DECAY),
        "parameter_counts": param_counts,
        "evaluations": evaluations,
    }

    if master_process:
        (output_dir / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
        (output_dir / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
        print0("---")
        print0(f"dsl_name:         {result['dsl_name']}")
        print0(f"val_bpb:          {result['val_bpb']:.6f}")
        print0(f"best_val_bpb:     {result['best_val_bpb']:.6f}")
        print0(f"opt_state_mem_mb: {result['opt_state_mem_mb']:.2f}")
        print0(f"peak_vram_mb:     {result['peak_vram_mb']:.1f}")
        print0(f"mfu_percent:      {result['mfu_percent']:.2f}")
        print0(f"num_params_M:     {result['num_params_M']:.1f}")
        print0(f"output_dir:       {output_dir}")

    compute_cleanup()

    if master_process and not args.skip_keepalive and GPU_RUN_PATH.exists():
        keepalive_log = output_dir / "gpu_keepalive.log"
        keepalive_gpus = args.keepalive_gpus or args.gpus
        with open(keepalive_log, "ab") as f:
            subprocess.Popen(
                [sys.executable, str(GPU_RUN_PATH), keepalive_gpus],
                stdout=f,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        print(f"[Keepalive] launched: {sys.executable} {GPU_RUN_PATH} {keepalive_gpus}")


if __name__ == "__main__":
    main()
