from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


AUTORESEARCH_DIR = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = AUTORESEARCH_DIR / "docs" / "figures"
DEFAULT_BEST_DISCOVERED_LABEL = "RS-MR"

BASELINE_LABELS = {
    "muon_dsl": "Muon",
    "adamw_dsl": "AdamW",
    "rmsprop_dsl": "RMSProp",
    "lion_dsl": "Lion",
    "sophia_dsl": "Sophia",
    "sgd_momentum_dsl": "SGD+Momentum",
}

BASELINE_STYLES = {
    "muon_dsl": {"color": "#111827", "linestyle": "--", "linewidth": 2.6},
    "adamw_dsl": {"color": "#b45309", "linestyle": "--", "linewidth": 2.2},
    "rmsprop_dsl": {"color": "#2563eb", "linestyle": "--", "linewidth": 2.2},
    "lion_dsl": {"color": "#dc2626", "linestyle": "--", "linewidth": 2.2},
    "sophia_dsl": {"color": "#7c3aed", "linestyle": "--", "linewidth": 2.2},
    "sgd_momentum_dsl": {"color": "#6b7280", "linestyle": "--", "linewidth": 2.2},
}


def _watchdog_timestamp(path: Path) -> str:
    match = re.search(r"watchdog_(\d{8}_\d{6})", str(path))
    return match.group(1) if match else ""


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def find_latest_complete_run(root: Path) -> Path:
    candidates: list[tuple[str, Path]] = []
    for ranking_path in root.glob("nanochat_*runs/watchdog_*/final_loss_ranking.json"):
        run_dir = ranking_path.parent
        summary_paths = sorted(run_dir.glob("rank_*/summary.json"))
        if len(summary_paths) != 16:
            continue
        try:
            sample = _load_json(summary_paths[0])
        except Exception:
            continue
        if sample.get("resource_env") != "nanochat":
            continue
        candidates.append((_watchdog_timestamp(run_dir), run_dir))
    if not candidates:
        raise FileNotFoundError("No complete 16-optimizer nanochat run with final_loss_ranking.json was found.")
    candidates.sort()
    return candidates[-1][1]


def build_series(
    run_dir: Path,
    *,
    only_best_discovered: bool = False,
    best_discovered_label: str = DEFAULT_BEST_DISCOVERED_LABEL,
) -> tuple[list[dict], dict]:
    ranking = _load_json(run_dir / "final_loss_ranking.json")
    discovered_idx = 0
    series: list[dict] = []
    label_map: dict[str, dict] = {}
    for row in ranking:
        summary = _load_json(run_dir / row["run_name"] / "summary.json")
        steps = [pt["step"] for pt in summary["evaluations"]]
        values = [pt["val_bpb"] for pt in summary["evaluations"]]
        label = row["label"]
        is_baseline = label in BASELINE_LABELS
        if is_baseline:
            display = BASELINE_LABELS[label]
            family = "baseline"
        else:
            discovered_idx += 1
            if only_best_discovered and discovered_idx == 1:
                display = best_discovered_label
            else:
                display = f"OE-{discovered_idx}"
            family = "discovered"
        if only_best_discovered and family == "discovered" and discovered_idx > 1:
            continue
        item = {
            "run_name": row["run_name"],
            "source_label": label,
            "display_label": display,
            "family": family,
            "steps": steps,
            "values": values,
            "final_val_bpb": row["final_val_bpb"],
            "best_val_bpb": row["best_val_bpb"],
            "opt_state_mem_mb": row["opt_state_mem_mb"],
            "final_rank": row["final_rank"],
        }
        series.append(item)
        label_map[display] = {
            "run_name": row["run_name"],
            "source_label": label,
            "final_rank": row["final_rank"],
            "final_val_bpb": row["final_val_bpb"],
            "opt_state_mem_mb": row["opt_state_mem_mb"],
        }
    return series, label_map


def make_plot(
    run_dir: Path,
    out_prefix: Path,
    *,
    only_best_discovered: bool = False,
    best_discovered_label: str = DEFAULT_BEST_DISCOVERED_LABEL,
    annotate_best: bool = True,
    max_step: int | None = None,
    legend_inside: bool = False,
    hide_footer: bool = False,
) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    series, label_map = build_series(
        run_dir,
        only_best_discovered=only_best_discovered,
        best_discovered_label=best_discovered_label,
    )
    if max_step is not None:
        filtered_series: list[dict] = []
        for row in series:
            pts = [(step, value) for step, value in zip(row["steps"], row["values"]) if step <= max_step]
            if not pts:
                continue
            new_row = dict(row)
            new_row["steps"] = [step for step, _ in pts]
            new_row["values"] = [value for _, value in pts]
            filtered_series.append(new_row)
        series = filtered_series

    fig, ax = plt.subplots(figsize=(12.5, 6.8))
    if legend_inside:
        fig.subplots_adjust(right=0.96, bottom=0.11 if hide_footer else 0.17)
    else:
        fig.subplots_adjust(right=0.77, bottom=0.11 if hide_footer else 0.17)

    discovered = [row for row in series if row["family"] == "discovered"]
    baselines = [row for row in series if row["family"] == "baseline"]
    discovered_colors = plt.cm.viridis(np.linspace(0.18, 0.92, len(discovered)))

    for idx, row in enumerate(discovered):
        is_best = idx == 0
        ax.plot(
            row["steps"],
            row["values"],
            color=discovered_colors[idx],
            linewidth=3.0 if is_best else 1.9,
            alpha=1.0 if idx < 5 else 0.9,
            label=row["display_label"],
            zorder=5 if is_best else 3,
        )
        ax.scatter(
            row["steps"][-1],
            row["values"][-1],
            color=discovered_colors[idx],
            s=34 if is_best else 24,
            zorder=6 if is_best else 4,
        )

    for row in baselines:
        style = BASELINE_STYLES[row["source_label"]]
        ax.plot(
            row["steps"],
            row["values"],
            label=row["display_label"],
            zorder=2,
            alpha=0.95,
            **style,
        )
        ax.scatter(
            row["steps"][-1],
            row["values"][-1],
            color=style["color"],
            s=24,
            zorder=3,
        )

    best = series[0]
    if annotate_best:
        ax.annotate(
            f"{best['display_label']} best: {best['final_val_bpb']:.4f}",
            xy=(best["steps"][-1], best["values"][-1]),
            xytext=(-120, -28),
            textcoords="offset points",
            fontsize=9,
            color="#111827",
            arrowprops={"arrowstyle": "->", "lw": 1.1, "color": "#374151"},
        )

    n_optimizers = len(series)
    if max_step is None:
        title_suffix = f"{n_optimizers} optimizers"
    else:
        title_suffix = f"{n_optimizers} optimizers, first {max_step} steps"
    ax.set_title(
        f"nanochat d21 native pretraining: validation loss vs step ({title_suffix})",
        fontsize=14,
        pad=12,
    )
    ax.set_xlabel("Training Step", fontsize=12)
    ax.set_ylabel("Validation Loss (BPB)", fontsize=12)
    plotted_steps = sorted({step for row in series for step in row["steps"]})
    x_min = plotted_steps[0]
    x_max = plotted_steps[-1]
    ax.set_xlim(x_min, x_max)
    ax.set_xticks(plotted_steps)
    ax.tick_params(axis="x", rotation=0)
    ax.grid(True, which="major", alpha=0.28)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if legend_inside:
        legend = ax.legend(
            loc="upper right",
            frameon=True,
            framealpha=0.95,
            fontsize=12.5,
            title="Optimizers",
            title_fontsize=14.0,
            borderpad=1.25,
            labelspacing=0.85,
            handlelength=3.2,
            handletextpad=1.0,
        )
    else:
        legend = ax.legend(
            loc="center left",
            bbox_to_anchor=(1.01, 0.5),
            frameon=True,
            framealpha=0.95,
            fontsize=12.5,
            title="Optimizers",
            title_fontsize=14.0,
            borderpad=1.25,
            labelspacing=0.85,
            handlelength=3.2,
            handletextpad=1.0,
        )
    legend.get_frame().set_edgecolor("#d1d5db")

    if not hide_footer:
        run_meta = _load_json(run_dir / series[0]["run_name"] / "summary.json")
        meta_text = (
            f"Run: {run_dir.name} | data env: nanochat | depth={run_meta['depth']} | "
            f"steps={run_meta['num_steps']} | world_size={run_meta['world_size']}"
        )
        fig.text(0.055, 0.03, meta_text, fontsize=9, color="#4b5563")

    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    png_path = out_prefix.with_suffix(".png")
    pdf_path = out_prefix.with_suffix(".pdf")
    map_path = out_prefix.with_name(out_prefix.name + "_label_map.json")
    fig.savefig(png_path, dpi=400, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    map_path.write_text(json.dumps(label_map, indent=2, ensure_ascii=False))
    plt.close(fig)
    print(f"saved_png={png_path}")
    print(f"saved_pdf={pdf_path}")
    print(f"saved_label_map={map_path}")
    print(f"source_run={run_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot the latest complete 16-optimizer nanochat pretraining curve.")
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Optional watchdog run directory. If omitted, auto-detect the latest complete run.",
    )
    parser.add_argument(
        "--out-prefix",
        type=Path,
        default=DEFAULT_OUT_DIR / "nanochat_d21_native_top16_loss_vs_step",
        help="Output prefix for .png/.pdf/.json files.",
    )
    parser.add_argument(
        "--only-best-discovered",
        action="store_true",
        help="Keep baselines plus only the best discovered optimizer.",
    )
    parser.add_argument(
        "--best-discovered-label",
        type=str,
        default=DEFAULT_BEST_DISCOVERED_LABEL,
        help="Legend label for the retained best discovered optimizer.",
    )
    parser.add_argument(
        "--no-best-annotation",
        action="store_true",
        help="Disable the end-of-curve arrow annotation for the best optimizer.",
    )
    parser.add_argument(
        "--max-step",
        type=int,
        default=None,
        help="Only plot evaluation points up to and including this step.",
    )
    parser.add_argument(
        "--legend-inside",
        action="store_true",
        help="Place the legend inside the plotting area.",
    )
    parser.add_argument(
        "--hide-footer",
        action="store_true",
        help="Hide the footer metadata text below the plot.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir or find_latest_complete_run(AUTORESEARCH_DIR)
    make_plot(
        run_dir,
        args.out_prefix,
        only_best_discovered=args.only_best_discovered,
        best_discovered_label=args.best_discovered_label,
        annotate_best=not args.no_best_annotation,
        max_step=args.max_step,
        legend_inside=args.legend_inside,
        hide_footer=args.hide_footer,
    )


if __name__ == "__main__":
    main()
