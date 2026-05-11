"""
Pareto frontier plots for optimizer-state memory vs val_bpb.

Outputs:
1. Historical/global plot compatible with the old script
2. Stage-specific Pareto plots for current multiscale search:
   - 49.8M
   - 96.0M
   - 201.1M
   - 514.3M
"""

from __future__ import annotations

import glob
import json
import os
import re
import sys
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

AUTORESEARCH_DIR = Path(__file__).resolve().parents[1]
if str(AUTORESEARCH_DIR) not in sys.path:
    sys.path.insert(0, str(AUTORESEARCH_DIR))

from runtime.repo_paths import DSL_COMPILER_DIR, ensure_sys_path

ROOT_DIR = str(AUTORESEARCH_DIR)
EVAL_DIR = str(AUTORESEARCH_DIR / "openevolve_optimizer")
ensure_sys_path(DSL_COMPILER_DIR, EVAL_DIR)

from DSL_compiler import compile_dsl_to_torch
import evaluator as oe_evaluator


EXP_DIR = os.path.join(ROOT_DIR, "experiments")

DEFAULT_OUT_PATH = os.path.join(ROOT_DIR, "pareto_bpb_opt_mem.png")
OUT_PATH = os.environ.get("PARETO_OUT_PATH", DEFAULT_OUT_PATH)
START_DATE = os.environ.get("PARETO_START_DATE")
END_DATE = os.environ.get("PARETO_END_DATE")

DSL_BASELINE_SUMMARY = os.path.join(EXP_DIR, "dsl_baselines", "summary.json")
DSL_BASELINE_META = {
    "adamw_dsl": {"label": "AdamW (DSL)", "color": "#ef9a9a", "marker": "s"},
    "sgd_momentum_dsl": {"label": "SGD+mom (DSL)", "color": "#ff7043", "marker": "s"},
    "lion_dsl": {"label": "Lion (DSL)", "color": "#ffcc02", "marker": "s"},
    "muon_dsl": {"label": "Muon (DSL)", "color": "#80cbc4", "marker": "s"},
    "sophia_dsl": {"label": "Sophia (DSL)", "color": "#ce93d8", "marker": "s"},
    "rmsprop_dsl": {"label": "RMSProp (DSL)", "color": "#90caf9", "marker": "s"},
}

STAGE_SPECS = [
    {
        "stage_names": ("stage_49p8m", "stage_60m"),
        "label": "49.8M",
        "profile_name": "gpt2_49p8m",
        "out_path": os.path.join(ROOT_DIR, "pareto_bpb_opt_mem_49p8m.png"),
    },
    {
        "stage_names": ("stage_96p0m", "stage_130m"),
        "label": "96.0M",
        "profile_name": "gpt2_96p0m",
        "out_path": os.path.join(ROOT_DIR, "pareto_bpb_opt_mem_96p0m.png"),
    },
    {
        "stage_names": ("stage_201p1m", "stage_350m"),
        "label": "201.1M",
        "profile_name": "gpt2_201p1m",
        "out_path": os.path.join(ROOT_DIR, "pareto_bpb_opt_mem_201p1m.png"),
    },
    {
        "stage_names": ("stage_514p3m", "stage_1b"),
        "label": "514.3M",
        "profile_name": "gpt2_514p3m",
        "out_path": os.path.join(ROOT_DIR, "pareto_bpb_opt_mem_514p3m.png"),
    },
]

_COMPILE_CACHE: dict[str, object | None] = {}


def is_pareto(bpbs: list[float], mems: list[float]) -> list[bool]:
    n = len(bpbs)
    dominated = [False] * n
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if (bpbs[j] <= bpbs[i] and mems[j] <= mems[i]) and (
                bpbs[j] < bpbs[i] or mems[j] < mems[i]
            ):
                dominated[i] = True
                break
    return [not x for x in dominated]


def _date_allowed(run_dir: str) -> bool:
    m = re.match(r"oe_(\d{8})_(\d{6})", run_dir)
    if not m:
        return True
    date = m.group(1)
    if START_DATE and date < START_DATE:
        return False
    if END_DATE and date > END_DATE:
        return False
    return True


def _load_dsl_text(exp_dir: str) -> str:
    dsl_path = os.path.join(exp_dir, "optimizer.dsl")
    if not os.path.exists(dsl_path):
        return ""
    with open(dsl_path) as f:
        return f.read().strip()


def _compile_for_plot(dsl_text: str):
    key = dsl_text
    if key in _COMPILE_CACHE:
        return _COMPILE_CACHE[key]
    try:
        result = compile_dsl_to_torch(dsl_text, "CompiledOptimizer")
        _COMPILE_CACHE[key] = result if result.ok else None
    except Exception:
        _COMPILE_CACHE[key] = None
    return _COMPILE_CACHE[key]


def _stage_specific_mem_mb(dsl_text: str, model_profile: str, fallback_mem: float) -> float:
    if not dsl_text:
        return fallback_mem
    compile_result = _compile_for_plot(dsl_text)
    if compile_result is None:
        return fallback_mem
    try:
        return float(oe_evaluator._estimate_state_memory_mb(compile_result, model_profile))
    except Exception:
        return fallback_mem


def _common_row(exp_dir: str, result: dict) -> dict:
    dsl_text = _load_dsl_text(exp_dir)
    run_dir = os.path.basename(exp_dir)
    return {
        "dir": run_dir,
        "timestamp": run_dir.replace("oe_", ""),
        "dsl": dsl_text,
        "result_path": os.path.join(exp_dir, "result.json"),
        "opt_mem_mb": float(result.get("opt_state_mem_mb", 0.0)),
        "n_states": int(result.get("n_states", 0)),
        "uses_masking": "block_mask(" in dsl_text,
        "uses_module_masking": "meta block_mask_granularity = module" in dsl_text,
        "uses_mask_seed": "meta mask_seed =" in dsl_text,
        "uses_block_state": "state_block " in dsl_text,
    }


def load_global_rows() -> list[dict]:
    rows = []
    pattern = os.path.join(EXP_DIR, "oe_*", "result.json")
    for rpath in glob.glob(pattern):
        exp_dir = os.path.dirname(rpath)
        run_dir = os.path.basename(exp_dir)
        if not _date_allowed(run_dir):
            continue
        try:
            with open(rpath) as f:
                d = json.load(f)
        except Exception:
            continue
        bpb = float(d.get("val_bpb", 9.9))
        mem = float(d.get("opt_state_mem_mb", 0.0))
        if bpb <= 0 or bpb >= 5 or mem <= 0:
            continue
        row = _common_row(exp_dir, d)
        row.update(
            {
                "bpb": bpb,
                "model_label": "global",
                "model_profile": d.get("last_model_profile", ""),
            }
        )
        rows.append(row)
    return rows


def load_stage_rows(stage_names: str | Iterable[str]) -> list[dict]:
    if isinstance(stage_names, str):
        stage_name_set = {stage_names}
    else:
        stage_name_set = set(stage_names)
    rows = []
    pattern = os.path.join(EXP_DIR, "oe_*", "result.json")
    for rpath in glob.glob(pattern):
        exp_dir = os.path.dirname(rpath)
        run_dir = os.path.basename(exp_dir)
        if not _date_allowed(run_dir):
            continue
        try:
            with open(rpath) as f:
                d = json.load(f)
        except Exception:
            continue
        mem = float(d.get("opt_state_mem_mb", 0.0))
        if mem <= 0:
            continue
        stage_results = d.get("stage_results", [])
        if not isinstance(stage_results, list):
            continue
        stage_match = None
        for stage in stage_results:
            if stage.get("stage_name") in stage_name_set:
                stage_match = stage
                break
        if not stage_match:
            continue
        bpb = float(stage_match.get("val_bpb", 9.9))
        if bpb <= 0 or bpb >= 5:
            continue
        row = _common_row(exp_dir, d)
        stage_profile = stage_match.get("model_profile", "")
        stage_mem_mb = _stage_specific_mem_mb(row["dsl"], stage_profile, row["opt_mem_mb"])
        row.update(
            {
                "bpb": bpb,
                "training_seconds": float(stage_match.get("training_seconds", 0.0)),
                "num_steps": float(stage_match.get("num_steps", 0.0)),
                "peak_vram_mb": float(stage_match.get("peak_vram_mb", 0.0)),
                "model_profile": stage_profile,
                "plot_mem_mb": stage_mem_mb,
            }
        )
        rows.append(row)
    return rows


def load_dsl_baselines() -> dict:
    baselines = {}
    if not os.path.exists(DSL_BASELINE_SUMMARY):
        return baselines
    with open(DSL_BASELINE_SUMMARY) as f:
        raw = json.load(f)
    for key, d in raw.items():
        meta = DSL_BASELINE_META.get(key, {})
        baselines[key] = {
            "bpb": float(d["val_bpb"]),
            "opt_mem_mb": float(d["opt_state_mem_mb"]),
            "n_states": int(d.get("n_states", 1)),
            "label": meta.get("label", key),
            "color": meta.get("color", "#aaaaaa"),
            "marker": meta.get("marker", "s"),
        }
    return baselines


def _style_axes(ax, fig) -> None:
    fig.patch.set_facecolor("#0f1117")
    ax.set_facecolor("#1a1d27")
    for spine in ax.spines.values():
        spine.set_color("#444")
    ax.tick_params(colors="#ccc", labelsize=10)
    ax.xaxis.label.set_color("#ccc")
    ax.yaxis.label.set_color("#ccc")
    ax.title.set_color("white")
    ax.grid(True, color="#2a2d3a", linewidth=0.8, linestyle="--", alpha=0.7)


def _placeholder_plot(out_path: str, title: str, subtitle: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    _style_axes(ax, fig)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.text(0.5, 0.58, title, ha="center", va="center", color="white", fontsize=16, fontweight="bold")
    ax.text(0.5, 0.45, subtitle, ha="center", va="center", color="#cbd5e1", fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def _short_update_expr(dsl_text: str) -> str:
    for line in dsl_text.splitlines():
        line = line.strip()
        if line.startswith("update"):
            short = line.replace("update = ", "", 1)
            if len(short) > 36:
                short = short[:34] + "…"
            return short
    return ""


def _print_frontier(rows: list[dict], title: str) -> list[dict]:
    if not rows:
        print(f"\n{title}: no valid rows")
        return []
    flags = is_pareto([r["bpb"] for r in rows], [r.get("plot_mem_mb", r["opt_mem_mb"]) for r in rows])
    frontier = sorted(
        [r for r, ok in zip(rows, flags) if ok],
        key=lambda x: x.get("plot_mem_mb", x["opt_mem_mb"]),
    )
    print(f"\n{title} frontier count: {len(frontier)}")
    print(f"{'Rank':<5} {'bpb':<10} {'mem(MB)':<12} {'n_states':<10} {'dir'}")
    print("-" * 100)
    for i, r in enumerate(frontier, 1):
        mem = r.get("plot_mem_mb", r["opt_mem_mb"])
        print(f"{i:<5} {r['bpb']:<10.4f} {mem:<12.3f} {r['n_states']:<10} {r['dir']}")
    return frontier


def _draw_frontier_plot(
    rows: list[dict],
    out_path: str,
    title: str,
    subtitle: str,
    include_baselines: bool = False,
    baselines: dict | None = None,
) -> None:
    if not rows:
        _placeholder_plot(out_path, title, "No valid points yet for this slice.")
        print(f"\n图表保存至: {out_path}")
        return

    pareto_flags = is_pareto(
        [r["bpb"] for r in rows],
        [r.get("plot_mem_mb", r["opt_mem_mb"]) for r in rows],
    )
    pareto_rows = [r for r, ok in zip(rows, pareto_flags) if ok]
    non_pareto_rows = [r for r, ok in zip(rows, pareto_flags) if not ok]
    pareto_rows_sorted = sorted(pareto_rows, key=lambda x: x.get("plot_mem_mb", x["opt_mem_mb"]))
    top_bg = sorted(non_pareto_rows, key=lambda x: x["bpb"])[:20]

    fig, ax = plt.subplots(figsize=(11, 7))
    _style_axes(ax, fig)

    state_colors = {1: "#4fc3f7", 2: "#81c784", 3: "#ffb74d", 4: "#f06292", 5: "#ce93d8"}
    mask_edge_color = "#ffd54f"
    nomask_edge_color = "white"

    if include_baselines and baselines:
        jitter = {
            "muon_dsl": -2.5,
            "sgd_momentum_dsl": 0,
            "rmsprop_dsl": 2.5,
            "lion_dsl": -1.2,
            "sophia_dsl": -1.2,
            "adamw_dsl": 1.2,
        }
        for key, cr in baselines.items():
            xj = cr["opt_mem_mb"] + jitter.get(key, 0)
            ax.scatter([xj], [cr["bpb"]], s=200, marker="s", color=cr["color"], zorder=7, edgecolors="white", linewidths=1.5)

    for r in top_bg:
        c = state_colors.get(r["n_states"], "#aaa")
        ax.scatter([r.get("plot_mem_mb", r["opt_mem_mb"])], [r["bpb"]], s=70, marker="o", color=c, zorder=4, edgecolors="#333", linewidths=0.5, alpha=0.50)

    best_bpb_row = min(pareto_rows_sorted, key=lambda x: x["bpb"])
    best_mem_row = min(pareto_rows_sorted, key=lambda x: x.get("plot_mem_mb", x["opt_mem_mb"]))
    label_set = {best_bpb_row["dir"], best_mem_row["dir"]}

    for r in pareto_rows_sorted:
        c = state_colors.get(r["n_states"], "#aaa")
        edge = mask_edge_color if r["uses_masking"] else nomask_edge_color
        x = r.get("plot_mem_mb", r["opt_mem_mb"])
        ax.scatter([x], [r["bpb"]], s=280, marker="*", color=c, zorder=9, edgecolors=edge, linewidths=2.2)
        if r["dir"] in label_set:
            tag = "best bpb" if r is best_bpb_row else "best mem"
            mask_tag = "masked" if r["uses_masking"] else "no-mask"
            label_text = f"[{tag} | {mask_tag}]  bpb={r['bpb']:.4f}\nupdate = {_short_update_expr(r['dsl'])}"
            xyoff = (-10, 14) if r is best_mem_row else (10, 14)
            ha = "right" if r is best_mem_row else "left"
            ax.annotate(
                label_text,
                (x, r["bpb"]),
                textcoords="offset points",
                xytext=xyoff,
                ha=ha,
                fontsize=8.5,
                color="#fde68a",
                fontweight="bold",
                arrowprops=dict(arrowstyle="-", color="#888", lw=1.0),
            )

    if len(pareto_rows_sorted) >= 2:
        ax.plot(
            [r.get("plot_mem_mb", r["opt_mem_mb"]) for r in pareto_rows_sorted],
            [r["bpb"] for r in pareto_rows_sorted],
            color="#26c6da",
            linewidth=2.2,
            alpha=0.9,
            linestyle="--",
            zorder=6,
            label="Pareto frontier",
        )

    legend_handles = []
    all_evolved = pareto_rows_sorted + top_bg
    for k in sorted(set(r["n_states"] for r in all_evolved)):
        legend_handles.append(mpatches.Patch(color=state_colors.get(k, "#aaa"), label=f"Evolved: {k} state(s)"))
    legend_handles += [
        plt.Line2D([0], [0], marker="*", color="w", markerfacecolor="#ccc", markeredgecolor=nomask_edge_color, markeredgewidth=2.0, markersize=13, linestyle="None", label="Pareto-optimal, no mask"),
        plt.Line2D([0], [0], marker="*", color="w", markerfacecolor="#ccc", markeredgecolor=mask_edge_color, markeredgewidth=2.0, markersize=13, linestyle="None", label="Pareto-optimal, uses block_mask"),
        plt.Line2D([0], [0], color="#26c6da", linewidth=2, linestyle="--", label="Pareto frontier"),
    ]
    if include_baselines and baselines:
        for _, cr in baselines.items():
            legend_handles.append(
                plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=cr["color"], markersize=9, linestyle="None", label=f"■ {cr['label']}")
            )
    ax.legend(
        handles=legend_handles,
        loc="upper right",
        fontsize=8.5,
        facecolor="#1a1d27",
        edgecolor="#555",
        labelcolor="#ccc",
        framealpha=0.9,
    )

    plot_mems = [r.get("plot_mem_mb", r["opt_mem_mb"]) for r in pareto_rows_sorted] + [
        r.get("plot_mem_mb", r["opt_mem_mb"]) for r in top_bg
    ]
    plot_bpbs = [r["bpb"] for r in pareto_rows_sorted] + [r["bpb"] for r in top_bg]
    if include_baselines and baselines:
        plot_mems += [cr["opt_mem_mb"] for cr in baselines.values()]
        plot_bpbs += [cr["bpb"] for cr in baselines.values()]
    xpad = (max(plot_mems) - min(plot_mems)) * 0.18 + 6
    ypad = (max(plot_bpbs) - min(plot_bpbs)) * 0.22 + 0.003
    ax.set_xlim(min(plot_mems) - xpad, max(plot_mems) + xpad * 2.2)
    ax.set_ylim(min(plot_bpbs) - ypad, max(plot_bpbs) + ypad)

    ax.set_xlabel("Optimizer State Memory  (MB, float32, from result.json)", fontsize=12)
    ax.set_ylabel("val BPB  (lower = better)", fontsize=12)
    ax.set_title(f"{title}\n{subtitle}", fontsize=12, pad=14)

    masked_frontier = [r for r in pareto_rows_sorted if r["uses_masking"]]
    ax.text(
        0.01,
        0.03,
        f"Frontier points: {len(pareto_rows_sorted)} | masked: {len(masked_frontier)}/{len(pareto_rows_sorted)}",
        transform=ax.transAxes,
        fontsize=8,
        color="#cbd5e1",
        verticalalignment="bottom",
        fontfamily="monospace",
    )

    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"\n图表保存至: {out_path}")


def main() -> None:
    print(f"日期过滤: start={START_DATE or 'None'}  end={END_DATE or 'None'}")

    global_rows = load_global_rows()
    print(f"共读取 {len(global_rows)} 条全局结果")
    if global_rows:
        baselines = load_dsl_baselines()
        if baselines:
            print(f"已加载 {len(baselines)} 个 DSL baseline")
        global_frontier = _print_frontier(global_rows, "Global")
        _draw_frontier_plot(
            global_rows,
            OUT_PATH,
            title=f"All Pareto-optimal Evolved DSL Optimizers ({len(global_frontier)} pts)",
            subtitle="Global val BPB vs Optimizer State Memory",
            include_baselines=True,
            baselines=baselines,
        )
    else:
        _placeholder_plot(OUT_PATH, "Global Pareto Frontier", "No valid global results found.")
        print(f"\n图表保存至: {OUT_PATH}")

    for spec in STAGE_SPECS:
        rows = load_stage_rows(spec["stage_names"])
        frontier = _print_frontier(rows, f"{spec['label']} ({spec['profile_name']})")
        _draw_frontier_plot(
            rows,
            spec["out_path"],
            title=f"Pareto Frontier for {spec['label']} Model",
            subtitle=f"{'/'.join(spec['stage_names'])}  |  val_bpb vs opt_state_mem_mb  |  {len(frontier)} frontier pts",
            include_baselines=False,
        )


if __name__ == "__main__":
    main()
