from __future__ import annotations

import json
import os
import re
from pathlib import Path


WORK_DIR = Path(__file__).resolve().parent
TOP100_DIR = WORK_DIR.parent / "pareto_opt" / "alltime_top100_20260324"
OUTPUT_DIR = WORK_DIR / "seeds" / "top100_alltime"


def _safe_slug(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_.-]+", "_", text.strip())
    slug = re.sub(r"_+", "_", slug).strip("_")
    return slug or "seed"


def _load_result(result_path: Path) -> dict:
    with result_path.open("r") as f:
        return json.load(f)


def _load_dsl(dsl_path: Path) -> str:
    with dsl_path.open("r") as f:
        return f.read().strip() + "\n"


def _render_seed_program(rank_name: str, metrics: dict, dsl_text: str) -> str:
    score = metrics.get("combined_score", "unknown")
    val_bpb = metrics.get("val_bpb", "unknown")
    mem_mb = metrics.get("opt_state_mem_mb", "unknown")
    n_states = metrics.get("n_states", "unknown")
    return f'''# Historical top seed imported from pareto_opt
# Source rank: {rank_name}
# combined_score: {score}
# val_bpb: {val_bpb}
# opt_state_mem_mb: {mem_mb}
# n_states: {n_states}

DSL = """
{dsl_text.rstrip()}
"""
'''


def main() -> None:
    if not TOP100_DIR.exists():
        raise SystemExit(f"Top100 directory not found: {TOP100_DIR}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for stale in OUTPUT_DIR.glob("*.py"):
        stale.unlink()

    generated = 0
    for rank_dir in sorted(TOP100_DIR.iterdir()):
        if not rank_dir.is_dir():
            continue
        dsl_path = rank_dir / "optimizer.dsl"
        result_path = rank_dir / "result.json"
        if not dsl_path.exists() or not result_path.exists():
            continue

        metrics = _load_result(result_path)
        dsl_text = _load_dsl(dsl_path)
        out_name = _safe_slug(rank_dir.name) + ".py"
        out_path = OUTPUT_DIR / out_name
        out_path.write_text(_render_seed_program(rank_dir.name, metrics, dsl_text))
        generated += 1

    manifest_path = OUTPUT_DIR / "manifest.json"
    manifest = {
        "source_top_dir": str(TOP100_DIR),
        "output_dir": str(OUTPUT_DIR),
        "generated": generated,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Generated {generated} top-seed wrappers in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
