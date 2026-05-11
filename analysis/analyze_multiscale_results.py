from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass


WORK_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPERIMENTS_DIR = os.path.join(WORK_DIR, "experiments")


@dataclass
class Candidate:
    exp_name: str
    result_path: str
    dsl_path: str
    combined_score: float
    cross_scale_score: float
    val_bpb: float
    final_stage_val_bpb: float
    opt_state_mem_mb: float
    completed_stages: int
    target_stages: int
    last_model_profile: str


def _iter_results():
    if not os.path.isdir(EXPERIMENTS_DIR):
        return
    for name in sorted(os.listdir(EXPERIMENTS_DIR)):
        if not name.startswith("oe_"):
            continue
        exp_dir = os.path.join(EXPERIMENTS_DIR, name)
        result_path = os.path.join(exp_dir, "result.json")
        if not os.path.exists(result_path):
            continue
        try:
            with open(result_path, "r") as f:
                result = json.load(f)
        except Exception:
            continue
        yield exp_dir, result


def _load_candidates() -> list[Candidate]:
    candidates = []
    for exp_dir, result in _iter_results():
        candidates.append(
            Candidate(
                exp_name=os.path.basename(exp_dir),
                result_path=os.path.join(exp_dir, "result.json"),
                dsl_path=os.path.join(exp_dir, "optimizer.dsl"),
                combined_score=float(result.get("combined_score", 0.0)),
                cross_scale_score=float(result.get("cross_scale_score", result.get("combined_score", 0.0))),
                val_bpb=float(result.get("val_bpb", 9.9)),
                final_stage_val_bpb=float(result.get("final_stage_val_bpb", 9.9)),
                opt_state_mem_mb=float(result.get("opt_state_mem_mb", 0.0)),
                completed_stages=int(result.get("completed_stages", 0)),
                target_stages=int(result.get("target_stages", 0)),
                last_model_profile=str(result.get("last_model_profile", "")),
            )
        )
    return candidates


def _pareto_front(candidates: list[Candidate]) -> list[Candidate]:
    front = []
    for cand in candidates:
        dominated = False
        for other in candidates:
            if other is cand:
                continue
            if (
                other.final_stage_val_bpb <= cand.final_stage_val_bpb
                and other.opt_state_mem_mb <= cand.opt_state_mem_mb
                and (
                    other.final_stage_val_bpb < cand.final_stage_val_bpb
                    or other.opt_state_mem_mb < cand.opt_state_mem_mb
                )
            ):
                dominated = True
                break
        if not dominated:
            front.append(cand)
    return sorted(front, key=lambda x: (x.opt_state_mem_mb, x.final_stage_val_bpb))


def _print_table(title: str, rows: list[Candidate]) -> None:
    print(f"\n{title}")
    print(
        "rank  exp_name               score     final_bpb  eff_bpb   mem_mb   "
        "stages  last_profile"
    )
    print("-" * 96)
    for i, cand in enumerate(rows, start=1):
        print(
            f"{i:>4}  {cand.exp_name:<20}  {cand.cross_scale_score:>7.4f}  "
            f"{cand.final_stage_val_bpb:>9.4f}  {cand.val_bpb:>7.4f}  "
            f"{cand.opt_state_mem_mb:>7.1f}  "
            f"{cand.completed_stages:>2}/{cand.target_stages:<2}    {cand.last_model_profile}"
        )


def main():
    parser = argparse.ArgumentParser(description="Analyze multiscale autoresearch results.")
    parser.add_argument("--top-k", type=int, default=20, help="How many top entries to print.")
    parser.add_argument(
        "--include-legacy",
        action="store_true",
        help="Include old single-scale results that do not have multiscale stage metadata.",
    )
    parser.add_argument(
        "--require-full-stages",
        action="store_true",
        help="Only consider results that completed all configured stages.",
    )
    args = parser.parse_args()

    candidates = _load_candidates()
    if not args.include_legacy:
        candidates = [c for c in candidates if c.target_stages > 0]
    if args.require_full_stages:
        candidates = [c for c in candidates if c.target_stages > 0 and c.completed_stages == c.target_stages]

    if not candidates:
        print("No result.json files found.")
        return

    ranked = sorted(
        candidates,
        key=lambda c: (-c.cross_scale_score, c.final_stage_val_bpb, c.opt_state_mem_mb),
    )
    pareto_input = [
        c for c in candidates
        if c.target_stages > 0 and c.completed_stages == c.target_stages and c.final_stage_val_bpb < 9.9
    ]
    pareto = _pareto_front(pareto_input)

    _print_table("Top Cross-Scale Results", ranked[: args.top_k])

    if pareto:
        _print_table("Pareto Front (final_stage_val_bpb vs opt_state_mem_mb)", pareto)
    else:
        print("\nPareto Front: no fully completed multiscale results yet.")


if __name__ == "__main__":
    main()
