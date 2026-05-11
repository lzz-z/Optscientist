"""Direct entrypoint for the multi-agent two-stage optimizer search."""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

WORK_DIR = Path(__file__).resolve().parent
if str(WORK_DIR) not in sys.path:
    sys.path.insert(0, str(WORK_DIR))

from runtime.env_file import load_env_file
from runtime.repo_paths import DSL_COMPILER_DIR, OPENEVOLVE_DIR, ensure_sys_path

ensure_sys_path(WORK_DIR, OPENEVOLVE_DIR, DSL_COMPILER_DIR)

from openevolve.config import load_config
from openevolve_optimizer.multi_agent.orchestrator import run_multi_agent_workflow


def _load_env_into_process() -> None:
    env_file = WORK_DIR / ".env"
    for key, value in load_env_file(env_file).items():
        os.environ.setdefault(key, value)


def _resolve_api_settings(args: argparse.Namespace) -> tuple[str, str, str]:
    env_file = WORK_DIR / ".env"
    env_values = load_env_file(env_file)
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
        or ""
    )
    return api_base, api_key, model


def _apply_llm_overrides(config_obj, args: argparse.Namespace) -> None:
    api_base, api_key, model = _resolve_api_settings(args)
    if api_base:
        config_obj.llm.api_base = api_base
    if api_key:
        config_obj.llm.api_key = api_key
    if model:
        config_obj.llm.primary_model = model
        config_obj.llm.primary_model_weight = 1.0
        config_obj.llm.secondary_model = None
        config_obj.llm.secondary_model_weight = None
        config_obj.llm.models = []
        config_obj.llm.evaluator_models = []
        config_obj.llm.rebuild_models()
    if args.reasoning_effort:
        config_obj.llm.reasoning_effort = args.reasoning_effort
        config_obj.llm.update_model_params({"reasoning_effort": args.reasoning_effort}, overwrite=True)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the multi-agent two-stage optimizer search.")
    parser.add_argument("--config", default=str(WORK_DIR / "openevolve_optimizer" / "config.yaml"))
    parser.add_argument("--output-dir", default=str(WORK_DIR / "openevolve_optimizer" / "multi_agent_runs" / "latest"))
    parser.add_argument("--initial-program", default=str(WORK_DIR / "openevolve_optimizer" / "initial_program.py"))
    parser.add_argument("--evaluation-file", default=str(WORK_DIR / "openevolve_optimizer" / "evaluator.py"))
    parser.add_argument("--train-gpu", default=os.environ.get("TRAIN_GPU_POOL", "0"))
    parser.add_argument("--api-base", default="")
    parser.add_argument("--api-key", default="")
    parser.add_argument("--model", default="")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-stage1-rounds", type=int, default=None)
    parser.add_argument("--max-stage2-rounds", type=int, default=None)
    parser.add_argument("--reasoning-effort", default="")
    return parser


async def _async_main(args: argparse.Namespace) -> int:
    os.chdir(WORK_DIR)
    _load_env_into_process()
    os.environ["TRAIN_GPU_POOL"] = args.train_gpu
    os.environ["TRAIN_GPU"] = args.train_gpu.split(",")[0]
    os.environ["CUDA_VISIBLE_DEVICES"] = args.train_gpu
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    config_obj = load_config(args.config)
    config_obj.multi_agent.enable_multi_agent = True
    if args.seed is not None:
        config_obj.random_seed = args.seed
        config_obj.database.random_seed = args.seed
        config_obj.llm.update_model_params({"random_seed": args.seed}, overwrite=True)
    if args.max_stage1_rounds is not None:
        config_obj.multi_agent.max_stage1_rounds = args.max_stage1_rounds
    if args.max_stage2_rounds is not None:
        config_obj.multi_agent.max_stage2_rounds = args.max_stage2_rounds
    _apply_llm_overrides(config_obj, args)

    best_program = await run_multi_agent_workflow(
        config=config_obj,
        initial_program_path=args.initial_program,
        evaluation_file=args.evaluation_file,
        output_dir=args.output_dir,
    )
    print("=" * 60, flush=True)
    print("MULTI-AGENT WORKFLOW COMPLETE", flush=True)
    if best_program is not None:
        reviewer = best_program.metadata.get("reviewer", {}) if isinstance(best_program.metadata, dict) else {}
        selection_score = reviewer.get("selection_score")
        objective_name = str(config_obj.multi_agent.objective_name or "maximize_combined_score")
        print(f"Objective     : {objective_name}", flush=True)
        if selection_score is not None:
            print(f"Selection     : {float(selection_score):.4f}", flush=True)
        print(f"Best score   : {best_program.metrics.get('combined_score', 0.0):.4f}", flush=True)
        print(f"Best val_bpb : {best_program.metrics.get('val_bpb', 'N/A')}", flush=True)
        print(best_program.code, flush=True)
    return 0


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()
    return asyncio.run(_async_main(args))


if __name__ == "__main__":
    raise SystemExit(main())
