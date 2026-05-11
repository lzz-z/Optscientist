"""
Plot the 16 nanochat-d21 300-step optimizer runs:

1. Validation BPB vs step for all 16 optimizers on one figure
2. Pareto frontier of final val_bpb vs optimizer-state memory

Data sources:
- autoresearch/nanochat_baseline6_runs/watchdog_20260406_220751
- autoresearch/nanochat_top10_runs/watchdog_20260405_223138
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe


ROOT = Path(os.environ.get("OPTSCIENIST_RESULT_ROOT", Path(__file__).resolve().parents[2]))
REPO = Path(__file__).parent
BASELINE_ROOT = ROOT / "nanochat_baseline6_runs" / "watchdog_20260406_220751"
TOP10_ROOT = ROOT / "nanochat_top10_runs" / "watchdog_20260405_223138"

BPB_CURVE_OUT = REPO / "nanochat_16opt_300step_bpb_vs_step.png"
PARETO_OUT = REPO / "nanochat_16opt_300step_pareto_bpb_vs_mem.png"


def is_pareto_optimal(records: list[dict]) -> list[bool]:
    """Minimize both val_bpb and opt_state_mem_mb."""
    n = len(records)
    dominated = [False] * n
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if (
                records[j]["val_bpb"] <= records[i]["val_bpb"]
                and records[j]["mem_mb"] <= records[i]["mem_mb"]
                and (
                    records[j]["val_bpb"] < records[i]["val_bpb"]
                    or records[j]["mem_mb"] < records[i]["mem_mb"]
                )
            ):
                dominated[i] = True
                break
    return [not d for d in dominated]


def run_label(run_dir: Path) -> str:
    name = run_dir.name
    if "__" in name:
        _, short = name.split("__", 1)
    else:
        short = name
    return short


def kind_of(run_dir: Path) -> str:
    return "baseline" if "dsl_baseline6" in str(run_dir) or "baseline6_runs" in str(run_dir) else "evolved"


def load_record(run_dir: Path) -> dict:
    result_path = run_dir / "result.json"
    data = json.loads(result_path.read_text())
    evals = data.get("evaluations", [])
    return {
        "run_dir": run_dir,
        "name": run_dir.name,
        "label": run_label(run_dir),
        "kind": kind_of(run_dir),
        "val_bpb": float(data["val_bpb"]),
        "best_val_bpb": float(data.get("best_val_bpb", data["val_bpb"])),
        "mem_mb": float(data["opt_state_mem_mb"]),
        "n_states": int(data.get("n_states", 0)),
        "num_steps": int(data.get("num_steps", 0)),
        "num_params_M": float(data.get("num_params_M", 0.0)),
        "training_seconds": float(data.get("training_seconds", 0.0)),
        "evaluations": [{"step": int(x["step"]), "val_bpb": float(x["val_bpb"])} for x in evals],
    }


def load_all_records() -> list[dict]:
    run_dirs = sorted(
        list(BASELINE_ROOT.glob("rank_*")) + list(TOP10_ROOT.glob("rank_*")),
        key=lambda p: p.name,
    )
    records = []
    for run_dir in run_dirs:
        result_path = run_dir / "result.json"
        if result_path.exists():
            records.append(load_record(run_dir))
    if not records:
        raise RuntimeError("No result.json files found for the 16 optimizer runs.")
    return records


def color_map(records: list[dict]) -> dict[str, str]:
    baseline_names = [r["name"] for r in records if r["kind"] == "baseline"]
    evolved_names = [r["name"] for r in records if r["kind"] == "evolved"]

    colors = {}
    baseline_palette = list(plt.cm.tab10.colors)
    evolved_palette = list(plt.cm.tab20.colors)

    for i, name in enumerate(baseline_names):
        colors[name] = baseline_palette[i % len(baseline_palette)]
    for i, name in enumerate(evolved_names):
        colors[name] = evolved_palette[i % len(evolved_palette)]
    return colors


def plot_bpb_vs_step(records: list[dict], colors: dict[str, str]) -> None:
    fig, ax = plt.subplots(figsize=(13, 8))

    for r in records:
        xs = [x["step"] for x in r["evaluations"]]
        ys = [x["val_bpb"] for x in r["evaluations"]]
        linestyle = "-" if r["kind"] == "evolved" else "--"
        linewidth = 2.2 if r["kind"] == "evolved" else 1.8
        alpha = 0.95 if r["kind"] == "evolved" else 0.85
        ax.plot(
            xs,
            ys,
            linestyle=linestyle,
            linewidth=linewidth,
            marker="o",
            markersize=5,
            alpha=alpha,
            color=colors[r["name"]],
            label=r["label"],
        )

        best_eval = min(r["evaluations"], key=lambda x: x["val_bpb"])
        ax.scatter(
            [best_eval["step"]],
            [best_eval["val_bpb"]],
            s=50,
            color=colors[r["name"]],
            edgecolors="black",
            linewidths=0.8,
            zorder=5,
        )

    ax.set_title("16 Optimizers on nanochat d21 (300 steps): Validation BPB vs Step", fontsize=14)
    ax.set_xlabel("step", fontsize=12)
    ax.set_ylabel("validation bpb", fontsize=12)
    ax.grid(True, alpha=0.25, linestyle="--")

    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=9, frameon=True)

    fig.tight_layout()
    fig.savefig(BPB_CURVE_OUT, dpi=170, bbox_inches="tight")


def plot_pareto(records: list[dict], colors: dict[str, str]) -> None:
    pareto_mask = is_pareto_optimal(records)
    for r, flag in zip(records, pareto_mask):
        r["pareto"] = flag

    fig, ax = plt.subplots(figsize=(10, 7))

    for r in records:
        marker = "o" if r["kind"] == "baseline" else "D"
        if r["pareto"]:
            marker = "*"
        size = 140 if not r["pareto"] else 300
        edge = "black" if r["pareto"] else "#444444"
        lw = 1.5 if r["pareto"] else 0.7

        ax.scatter(
            r["mem_mb"],
            r["val_bpb"],
            s=size,
            marker=marker,
            c=[colors[r["name"]]],
            edgecolors=edge,
            linewidths=lw,
            alpha=0.95,
            zorder=6 if r["pareto"] else 4,
        )

        ax.annotate(
            r["label"],
            (r["mem_mb"], r["val_bpb"]),
            xytext=(8, 6),
            textcoords="offset points",
            fontsize=8.5,
            color="#111111",
            path_effects=[pe.withStroke(linewidth=2.4, foreground="white")],
        )

    pareto_pts = sorted(
        [(r["mem_mb"], r["val_bpb"]) for r in records if r["pareto"]],
        key=lambda x: x[0],
    )
    if len(pareto_pts) >= 2:
        px, py = zip(*pareto_pts)
        sx, sy = [px[0]], [py[0]]
        for i in range(1, len(px)):
            sx.append(px[i])
            sy.append(sy[-1])
            sx.append(px[i])
            sy.append(py[i])
        ax.plot(sx, sy, "k--", lw=1.5, alpha=0.55, label="Pareto frontier", zorder=3)

    ax.set_title("Pareto Frontier: Validation BPB vs Optimizer-State Memory (16 optimizers, 300 steps)", fontsize=13)
    ax.set_xlabel("optimizer-state memory (MB, lower is better)", fontsize=12)
    ax.set_ylabel("final validation bpb (lower is better)", fontsize=12)
    ax.grid(True, alpha=0.25, linestyle="--")
    ax.legend(loc="upper right", fontsize=9)

    xs = [r["mem_mb"] for r in records]
    ys = [r["val_bpb"] for r in records]
    ax.set_xlim(min(xs) - 50, max(xs) + 120)
    ax.set_ylim(min(ys) - 0.03, max(ys) + 0.12)

    fig.tight_layout()
    fig.savefig(PARETO_OUT, dpi=170, bbox_inches="tight")


def print_summary(records: list[dict]) -> None:
    ranked = sorted(records, key=lambda r: r["val_bpb"])
    print("\n# 16 optimizers (300-step nanochat d21)")
    print(f"{'rank':<5}{'label':<34}{'kind':<10}{'bpb':<12}{'mem_mb':<12}{'states':<8}")
    print("-" * 86)
    for idx, r in enumerate(ranked, 1):
        print(
            f"{idx:<5}{r['label']:<34}{r['kind']:<10}"
            f"{r['val_bpb']:<12.6f}{r['mem_mb']:<12.2f}{r['n_states']:<8d}"
        )


def main() -> None:
    records = load_all_records()
    colors = color_map(records)
    print_summary(records)
    plot_bpb_vs_step(records, colors)
    plot_pareto(records, colors)
    print(f"\nSaved BPB-vs-step plot: {BPB_CURVE_OUT}")
    print(f"Saved Pareto plot:      {PARETO_OUT}")


if __name__ == "__main__":
    main()
