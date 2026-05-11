from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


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
    "muon_dsl": {"color": "#111827", "linestyle": "--", "linewidth": 2.4},
    "adamw_dsl": {"color": "#b45309", "linestyle": "--", "linewidth": 1.9},
    "rmsprop_dsl": {"color": "#2563eb", "linestyle": "--", "linewidth": 1.9},
    "lion_dsl": {"color": "#dc2626", "linestyle": "--", "linewidth": 1.9},
    "sophia_dsl": {"color": "#7c3aed", "linestyle": "--", "linewidth": 1.9},
    "sgd_momentum_dsl": {"color": "#6b7280", "linestyle": "--", "linewidth": 1.9},
}

TRAIN_LOSS_RE = re.compile(r"^step\s+(\d{5})/(\d{5}) .*?\| loss: ([0-9.]+) \|")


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


def parse_train_loss(log_path: Path) -> tuple[list[int], list[float]]:
    steps: list[int] = []
    losses: list[float] = []
    for line in log_path.read_text().splitlines():
        match = TRAIN_LOSS_RE.match(line)
        if not match:
            continue
        steps.append(int(match.group(1)))
        losses.append(float(match.group(3)))
    if not steps:
        raise ValueError(f"No training-loss step lines found in {log_path}")
    return steps, losses


def find_log_for_run(run_dir: Path, run_name: str) -> Path:
    logs_dir = run_dir / "logs"
    matches = sorted(logs_dir.glob(f"*_{run_name}__attempt*.log"))
    if not matches:
        raise FileNotFoundError(f"No log file found for {run_name} in {logs_dir}")
    return matches[-1]


def build_top7_series(
    run_dir: Path,
    *,
    best_discovered_label: str = DEFAULT_BEST_DISCOVERED_LABEL,
) -> tuple[list[dict], dict]:
    ranking = _load_json(run_dir / "final_loss_ranking.json")
    discovered_seen = 0
    series: list[dict] = []
    label_map: dict[str, dict] = {}

    for row in ranking:
        source_label = row["label"]
        is_baseline = source_label in BASELINE_LABELS
        if is_baseline:
            display_label = BASELINE_LABELS[source_label]
            family = "baseline"
        else:
            discovered_seen += 1
            if discovered_seen > 1:
                continue
            display_label = best_discovered_label
            family = "discovered"

        log_path = find_log_for_run(run_dir, row["run_name"])
        steps, losses = parse_train_loss(log_path)
        item = {
            "run_name": row["run_name"],
            "source_label": source_label,
            "display_label": display_label,
            "family": family,
            "steps": steps,
            "losses": losses,
            "final_val_bpb": row["final_val_bpb"],
            "final_rank": row["final_rank"],
            "log_path": str(log_path),
        }
        series.append(item)
        label_map[display_label] = {
            "run_name": row["run_name"],
            "source_label": source_label,
            "final_rank": row["final_rank"],
            "final_val_bpb": row["final_val_bpb"],
            "log_path": str(log_path),
        }

    series.sort(key=lambda row: (0 if row["family"] == "discovered" else 1, row["final_rank"]))
    return series, label_map


def make_plot(
    run_dir: Path,
    out_prefix: Path,
    *,
    best_discovered_label: str = DEFAULT_BEST_DISCOVERED_LABEL,
    max_step: int | None = None,
    legend_inside: bool = False,
    hide_footer: bool = False,
) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    series, label_map = build_top7_series(run_dir, best_discovered_label=best_discovered_label)
    if max_step is not None:
        filtered_series: list[dict] = []
        for row in series:
            pts = [(step, loss) for step, loss in zip(row["steps"], row["losses"]) if step <= max_step]
            if not pts:
                continue
            new_row = dict(row)
            new_row["steps"] = [step for step, _ in pts]
            new_row["losses"] = [loss for _, loss in pts]
            filtered_series.append(new_row)
        series = filtered_series

    fig, ax = plt.subplots(figsize=(12.5, 6.8))
    if legend_inside:
        fig.subplots_adjust(right=0.96, bottom=0.11 if hide_footer else 0.17)
    else:
        fig.subplots_adjust(right=0.77, bottom=0.11 if hide_footer else 0.17)

    for row in series:
        if row["family"] == "discovered":
            ax.plot(
                row["steps"],
                row["losses"],
                label=row["display_label"],
                color="#059669",
                linewidth=2.8,
                zorder=5,
            )
        else:
            style = BASELINE_STYLES[row["source_label"]]
            ax.plot(
                row["steps"],
                row["losses"],
                label=row["display_label"],
                alpha=0.95,
                zorder=3,
                **style,
            )

    title_text = "nanochat d21 native pretraining: training loss vs step"
    ax.set_title(title_text, fontsize=14, pad=12)
    ax.set_xlabel("Training Step", fontsize=12)
    ax.set_ylabel("Training Loss", fontsize=12)
    plotted_steps = sorted({step for row in series for step in row["steps"]})
    x_min = plotted_steps[0]
    x_max = plotted_steps[-1]
    ax.set_xlim(x_min, x_max)
    tick_candidates = [0, 100, 200, 300, 400, 500] if max_step is not None and max_step <= 500 else [0, 500, 1000, 1500, 2000, 2500, 2999]
    ticks = [tick for tick in tick_candidates if x_min <= tick <= x_max]
    if x_max not in ticks:
        ticks.append(x_max)
    ax.set_xticks(ticks)
    ax.set_xticklabels(["3000" if tick == 2999 else str(tick) for tick in ticks])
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
        summary = _load_json(run_dir / "rank_001__muon_dsl" / "summary.json")
        meta_text = (
            f"Run: {run_dir.name} | data env: nanochat | depth={summary['depth']} | "
            f"steps={summary['num_steps']} | world_size={summary['world_size']}"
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
    parser = argparse.ArgumentParser(description="Plot 3000-step training-loss curves for RS-MR + 6 baselines.")
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Optional watchdog run directory. If omitted, auto-detect the latest complete run.",
    )
    parser.add_argument(
        "--out-prefix",
        type=Path,
        default=DEFAULT_OUT_DIR / "nanochat_d21_native_7opt_train_loss_vs_step",
        help="Output prefix for .png/.pdf/.json files.",
    )
    parser.add_argument(
        "--best-discovered-label",
        type=str,
        default=DEFAULT_BEST_DISCOVERED_LABEL,
        help="Legend label for the retained best discovered optimizer.",
    )
    parser.add_argument(
        "--max-step",
        type=int,
        default=None,
        help="Only plot training steps up to and including this step.",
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
        best_discovered_label=args.best_discovered_label,
        max_step=args.max_step,
        legend_inside=args.legend_inside,
        hide_footer=args.hide_footer,
    )


if __name__ == "__main__":
    main()
