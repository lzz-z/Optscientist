"""
Train a nanochat-style depth-21 base model with a DSL optimizer using nanochat's
native pretraining data pipeline.

This script is parallel to `train_nanochat_d21_dsl.py`, but intentionally uses:
- nanochat tokenizer/data/validation pipeline
- nanochat-style scaling-law batch size logic
- nanochat-style LR / momentum / weight-decay scheduling
- a 21-layer model (~1.1B params) instead of the earlier 26-layer run

The goal is to keep the long-run recipe close to the previous formal nanochat
pretraining setup, while swapping in DSL optimizers for transformer block
matrices.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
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

from runtime.repo_paths import GPU_RUN_PATH, NANOCHAT_DIR, ensure_sys_path

DEFAULT_NANOCHAT_BASE_DIR = AUTORESEARCH_DIR / ".cache" / "nanochat"
ensure_sys_path(AUTORESEARCH_DIR, NANOCHAT_DIR)

from trainers.train_nanochat_d21_dsl import (
    AdamWOptimizer,
    compile_and_materialize_dsl,
    count_states,
    estimate_state_memory_mb,
    reduce_scalar,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train nanochat d21 with a DSL optimizer on native nanochat data")
    parser.add_argument("--dsl-path", type=str, required=True, help="Path to .dsl or wrapper .py containing DSL")
    parser.add_argument("--output-dir", type=str, default="", help="Where to write artifacts/results")
    parser.add_argument("--gpus", type=str, default="0,1,2,3,4,5,6,7", help="GPU ids for torchrun and gpu_run keepalive")
    parser.add_argument("--keepalive-gpus", type=str, default="", help="GPU list for gpu_run.py (defaults to --gpus)")
    parser.add_argument("--skip-keepalive", action="store_true", help="Do not launch gpu_run.py after training")
    parser.add_argument(
        "--nanochat-base-dir",
        type=str,
        default=str(DEFAULT_NANOCHAT_BASE_DIR),
        help="Base cache dir for nanochat data/tokenizer/token_bytes",
    )
    parser.add_argument("--model-vocab-size", type=int, default=32768, help="Keep 32768 to match nanochat pretraining setup")
    parser.add_argument("--depth", type=int, default=21, help="nanochat depth (default: 21)")
    parser.add_argument("--aspect-ratio", type=int, default=64)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--window-pattern", type=str, default="SSSL")
    parser.add_argument("--device-batch-size", type=int, default=16, help="Per-rank micro-batch, aligned with prior nanochat long run")
    parser.add_argument("--total-batch-size", type=int, default=-1, help="-1 means auto-compute like nanochat base_train.py")
    parser.add_argument("--num-iterations", type=int, default=3000)
    parser.add_argument("--target-param-data-ratio", type=float, default=10.5)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--eval-tokens", type=int, default=40 * 524288)
    parser.add_argument("--embedding-lr", type=float, default=0.3)
    parser.add_argument("--unembedding-lr", type=float, default=0.004)
    parser.add_argument("--scalar-lr", type=float, default=0.5)
    parser.add_argument("--weight-decay", type=float, default=0.2, help="Reference matrix weight decay before nanochat scaling")
    parser.add_argument("--adam-beta1", type=float, default=0.8)
    parser.add_argument("--adam-beta2", type=float, default=0.95)
    parser.add_argument("--dsl-default-lr", type=float, default=0.02)
    parser.add_argument("--dsl-default-wd", type=float, default=0.2)
    parser.add_argument("--warmup-ratio", type=float, default=0.0)
    parser.add_argument("--warmdown-ratio", type=float, default=0.5)
    parser.add_argument("--final-lr-frac", type=float, default=0.0)
    parser.add_argument("--no-compile-model", action="store_false", dest="compile_model", help="Disable model compilation")
    parser.add_argument("--_launched_ddp", action="store_true", help=argparse.SUPPRESS)
    parser.set_defaults(compile_model=True)
    return parser.parse_args()


def build_native_output_dir(args: argparse.Namespace, rank: int) -> Path:
    if args.output_dir:
        out = Path(args.output_dir)
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        stem = Path(args.dsl_path).stem
        out = AUTORESEARCH_DIR / "nanochat_dsl_native_runs" / f"d21_native_{stem}_{ts}"
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
    if dist.is_initialized():
        dist.barrier()
    return out


def maybe_self_launch_ddp_native(args: argparse.Namespace) -> None:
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


def build_model_meta(depth: int, aspect_ratio: int, head_dim: int, max_seq_len: int, vocab_size: int, window_pattern: str):
    from nanochat.gpt import GPT, GPTConfig

    base_dim = depth * aspect_ratio
    model_dim = ((base_dim + head_dim - 1) // head_dim) * head_dim
    num_heads = model_dim // head_dim
    config = GPTConfig(
        sequence_len=max_seq_len,
        vocab_size=vocab_size,
        n_layer=depth,
        n_head=num_heads,
        n_kv_head=num_heads,
        n_embd=model_dim,
        window_pattern=window_pattern,
    )
    with torch.device("meta"):
        model = GPT(config)
    return model


def get_scaling_params(model) -> int:
    params_counts = model.num_scaling_params()
    return params_counts["transformer_matrices"] + params_counts["lm_head"]


def compute_total_batch_size(args: argparse.Namespace) -> tuple[int, int, float, float]:
    model_meta = build_model_meta(
        args.depth,
        args.aspect_ratio,
        args.head_dim,
        args.max_seq_len,
        args.model_vocab_size,
        args.window_pattern,
    )
    num_scaling_params = get_scaling_params(model_meta)
    target_tokens = int(args.target_param_data_ratio * num_scaling_params)

    d12_ref = build_model_meta(
        12,
        args.aspect_ratio,
        args.head_dim,
        args.max_seq_len,
        args.model_vocab_size,
        args.window_pattern,
    )
    d_ref = args.target_param_data_ratio * get_scaling_params(d12_ref)
    b_ref = 2**19

    total_batch_size = args.total_batch_size
    if total_batch_size == -1:
        batch_size_ratio = target_tokens / d_ref
        predicted_batch_size = b_ref * batch_size_ratio ** 0.383
        total_batch_size = 2 ** round(math.log2(predicted_batch_size))

    batch_lr_scale = (total_batch_size / b_ref) ** 0.5
    weight_decay_scaled = args.weight_decay * math.sqrt(total_batch_size / b_ref) * (d_ref / target_tokens)
    return total_batch_size, target_tokens, batch_lr_scale, weight_decay_scaled


def main() -> None:
    args = parse_args()
    maybe_self_launch_ddp_native(args)

    os.environ["NANOCHAT_BASE_DIR"] = str(Path(args.nanochat_base_dir).resolve())

    from nanochat.common import compute_cleanup, compute_init, get_peak_flops, print0
    from nanochat.dataloader import (
        tokenizing_distributed_data_loader_bos_bestfit,
        tokenizing_distributed_data_loader_with_state_bos_bestfit,
    )
    from nanochat.gpt import GPT, GPTConfig
    from nanochat.loss_eval import evaluate_bpb
    from nanochat.tokenizer import get_token_bytes, get_tokenizer

    t_start = time.time()
    ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init("cuda")
    master_process = ddp_rank == 0
    autocast_ctx = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    synchronize = torch.cuda.synchronize

    output_dir = build_native_output_dir(args, ddp_rank)
    compile_result, dsl_cfg, CompiledOptimizer = compile_and_materialize_dsl(args, output_dir, ddp_rank)

    tokenizer = get_tokenizer()
    token_bytes = get_token_bytes(device=device)
    tokenizer_vocab_size = tokenizer.get_vocab_size()
    model_vocab_size = int(args.model_vocab_size)
    if model_vocab_size < tokenizer_vocab_size:
        raise ValueError(
            f"model_vocab_size ({model_vocab_size}) must be >= tokenizer_vocab_size ({tokenizer_vocab_size})"
        )

    total_batch_size, target_tokens, batch_lr_scale, weight_decay_scaled = compute_total_batch_size(args)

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
        val_loader = tokenizing_distributed_data_loader_bos_bestfit(
            tokenizer,
            args.device_batch_size,
            args.max_seq_len,
            split="val",
            device=device,
        )
        eval_steps = args.eval_tokens // (args.device_batch_size * args.max_seq_len * ddp_world_size)
        return evaluate_bpb(eval_model, val_loader, eval_steps, token_bytes)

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

    adamw_groups = [
        dict(params=list(orig_model.lm_head.parameters()), lr=args.unembedding_lr * batch_lr_scale, betas=(args.adam_beta1, args.adam_beta2), eps=1e-10, weight_decay=0.0),
        dict(params=list(orig_model.transformer.wte.parameters()), lr=args.embedding_lr * batch_lr_scale, betas=(args.adam_beta1, args.adam_beta2), eps=1e-10, weight_decay=0.0),
        dict(params=list(orig_model.value_embeds.parameters()), lr=args.embedding_lr * batch_lr_scale, betas=(args.adam_beta1, args.adam_beta2), eps=1e-10, weight_decay=0.0),
        dict(params=[orig_model.resid_lambdas], lr=args.scalar_lr * 0.01 * batch_lr_scale, betas=(args.adam_beta1, args.adam_beta2), eps=1e-10, weight_decay=0.0),
        dict(params=[orig_model.x0_lambdas], lr=args.scalar_lr * batch_lr_scale, betas=(0.96, 0.95), eps=1e-10, weight_decay=0.0),
    ]
    adamw_opt = AdamWOptimizer(adamw_groups)

    dsl_hparams = dict(compile_result.hparams or {})
    raw_matrix_lr = float(dsl_hparams.get("lr", args.dsl_default_lr))
    dsl_init_kwargs = dict(dsl_hparams)
    dsl_init_kwargs["lr"] = raw_matrix_lr * batch_lr_scale
    dsl_init_kwargs["wd"] = weight_decay_scaled
    dsl_opt = CompiledOptimizer(matrix_params, **dsl_init_kwargs)

    for group in list(adamw_opt.param_groups) + list(dsl_opt.param_groups):
        group["initial_lr"] = group["lr"]

    tokens_per_fwdbwd = args.device_batch_size * args.max_seq_len
    world_tokens_per_fwdbwd = tokens_per_fwdbwd * ddp_world_size
    assert total_batch_size % world_tokens_per_fwdbwd == 0
    grad_accum_steps = total_batch_size // world_tokens_per_fwdbwd

    if master_process:
        run_meta = {
            "dsl_path": str(Path(args.dsl_path).resolve()),
            "gpus": args.gpus,
            "resource_env": "nanochat",
            "nanochat_base_dir": str(Path(args.nanochat_base_dir).resolve()),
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
                "raw_matrix_lr": raw_matrix_lr,
                "scaled_matrix_lr": raw_matrix_lr * batch_lr_scale,
                "scaled_weight_decay": weight_decay_scaled,
                "n_states": n_states,
                "opt_state_mem_mb": opt_state_mem_mb,
            },
            "batching": {
                "total_batch_size": total_batch_size,
                "grad_accum_steps": grad_accum_steps,
                "target_tokens": target_tokens,
                "batch_lr_scale": batch_lr_scale,
            },
        }
        (output_dir / "run_config.json").write_text(json.dumps(run_meta, indent=2, ensure_ascii=False))
        print0(f"[Run] output_dir={output_dir}")
        print0(
            f"[Run] DSL={run_meta['optimizer']['dsl_name']} | opt_state_mem_mb={opt_state_mem_mb:.2f} | "
            f"scaled_matrix_lr={run_meta['optimizer']['scaled_matrix_lr']:.6f}"
        )
        print0(f"[Data] nanochat_base_dir={run_meta['nanochat_base_dir']}")
        print0(
            f"[Model] depth={args.depth} model_dim={model_dim} n_head={num_heads} "
            f"params={num_params/1e6:.1f}M tokenizer_vocab={tokenizer_vocab_size} model_vocab={model_vocab_size}"
        )
        print0(
            f"[Batch] total_batch_size={total_batch_size:,} device_batch_size={args.device_batch_size} "
            f"grad_accum_steps={grad_accum_steps} batch_lr_scale={batch_lr_scale:.4f}"
        )

    def get_lr_multiplier(it: int) -> float:
        warmup_iters = round(args.warmup_ratio * args.num_iterations)
        warmdown_iters = round(args.warmdown_ratio * args.num_iterations)
        if warmup_iters > 0 and it < warmup_iters:
            return (it + 1) / warmup_iters
        if warmdown_iters <= 0 or it <= args.num_iterations - warmdown_iters:
            return 1.0
        progress = (args.num_iterations - it) / warmdown_iters
        return progress * 1.0 + (1 - progress) * args.final_lr_frac

    def get_muon_momentum(it: int) -> float:
        frac = min(it / 300, 1.0)
        return (1 - frac) * 0.85 + frac * 0.95

    def get_weight_decay(it: int) -> float:
        return weight_decay_scaled * (1 - it / args.num_iterations)

    smooth_train_loss = 0.0
    total_training_time = 0.0
    best_val_bpb = float("inf")
    last_val_bpb = float("inf")
    evaluations = []

    model.train()
    for step in range(args.num_iterations):
        synchronize()
        t0 = time.time()
        for micro_step in range(grad_accum_steps):
            sync_ctx = model.no_sync() if ddp and micro_step < grad_accum_steps - 1 else nullcontext()
            with sync_ctx:
                with autocast_ctx:
                    loss = model(x, y)
                train_loss = loss.detach()
                (loss / grad_accum_steps).backward()
            x, y, dataloader_state = next(train_loader)

        lrm = get_lr_multiplier(step)
        muon_momentum = get_muon_momentum(step)
        muon_weight_decay = get_weight_decay(step)
        for group in adamw_opt.param_groups:
            group["lr"] = group["initial_lr"] * lrm
        for group in dsl_opt.param_groups:
            group["lr"] = group["initial_lr"] * lrm
            if "momentum" in group:
                group["momentum"] = muon_momentum
            if "wd" in group:
                group["wd"] = muon_weight_decay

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
        tok_per_sec = int(total_batch_size / dt)
        mfu = 100 * num_flops_per_token * total_batch_size / dt / (gpu_peak_flops * ddp_world_size)

        if master_process:
            pct_done = 100 * (step + 1) / args.num_iterations
            print0(
                f"step {step:05d}/{args.num_iterations:05d} ({pct_done:.1f}%) | "
                f"loss: {debiased_smooth_loss:.6f} | lrm: {lrm:.2f} | "
                f"mom: {muon_momentum:.3f} | wd: {muon_weight_decay:.6f} | "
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

    total_tokens = total_batch_size * args.num_iterations
    steady_steps = max(0, args.num_iterations - 10)
    steady_state_mfu = 0.0
    if total_training_time > 0 and steady_steps > 0:
        steady_state_mfu = (
            100
            * num_flops_per_token
            * total_batch_size
            * steady_steps
            / total_training_time
            / (gpu_peak_flops * ddp_world_size)
        )

    result = {
        "dsl_name": str(getattr(dsl_cfg, "DSL_NAME", Path(args.dsl_path).stem)),
        "dsl_path": str(Path(args.dsl_path).resolve()),
        "model_name": "nanochat_d21_native",
        "resource_env": "nanochat",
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
        "total_batch_size": total_batch_size,
        "grad_accum_steps": grad_accum_steps,
        "window_pattern": args.window_pattern,
        "eval_tokens": args.eval_tokens,
        "raw_matrix_lr": raw_matrix_lr,
        "scaled_matrix_lr": raw_matrix_lr * batch_lr_scale,
        "scaled_weight_decay": weight_decay_scaled,
        "batch_lr_scale": batch_lr_scale,
        "parameter_counts": param_counts,
        "evaluations": evaluations,
    }

    if master_process:
        (output_dir / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
        (output_dir / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
        print0("---")
        print0(f"dsl_name:            {result['dsl_name']}")
        print0(f"val_bpb:             {result['val_bpb']:.6f}")
        print0(f"best_val_bpb:        {result['best_val_bpb']:.6f}")
        print0(f"opt_state_mem_mb:    {result['opt_state_mem_mb']:.2f}")
        print0(f"peak_vram_mb:        {result['peak_vram_mb']:.1f}")
        print0(f"mfu_percent:         {result['mfu_percent']:.2f}")
        print0(f"num_params_M:        {result['num_params_M']:.1f}")
        print0(f"total_batch_size:    {result['total_batch_size']:,}")
        print0(f"grad_accum_steps:    {result['grad_accum_steps']}")
        print0(f"output_dir:          {output_dir}")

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
