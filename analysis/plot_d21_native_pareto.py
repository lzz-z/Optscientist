from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


AUTORESEARCH_DIR = Path(__file__).resolve().parents[1]
RUN_DIR = AUTORESEARCH_DIR / "nanochat_16x3k_native_runs" / "watchdog_20260415_115555"
RANKING_PATH = RUN_DIR / "final_loss_ranking.json"
OUT_PREFIX = AUTORESEARCH_DIR / "docs" / "figures" / "nanochat_d21_native_pareto_rsmr"

BASELINE_LABELS = {
    "muon_dsl": "Muon",
    "adamw_dsl": "AdamW",
    "rmsprop_dsl": "RMSProp",
    "lion_dsl": "Lion",
    "sophia_dsl": "Sophia",
    "sgd_momentum_dsl": "SGD+Momentum",
}


def load_rows() -> list[dict]:
    rows = json.loads(RANKING_PATH.read_text())
    discovered_idx = 0
    out: list[dict] = []
    for row in rows:
        source = row["label"]
        is_baseline = source in BASELINE_LABELS
        if is_baseline:
            display = BASELINE_LABELS[source]
            family = "baseline"
        else:
            discovered_idx += 1
            display = "RS-MR" if discovered_idx == 1 else f"OE-{discovered_idx}"
            family = "discovered"
        new_row = dict(row)
        new_row["display_label"] = display
        new_row["family"] = family
        out.append(new_row)
    return out


def pareto_flags(rows: list[dict], x_key: str) -> list[bool]:
    flags: list[bool] = []
    for i, a in enumerate(rows):
        dominated = False
        for j, b in enumerate(rows):
            if i == j:
                continue
            if (
                b[x_key] <= a[x_key]
                and b["final_val_bpb"] <= a["final_val_bpb"]
                and (b[x_key] < a[x_key] or b["final_val_bpb"] < a["final_val_bpb"])
            ):
                dominated = True
                break
        flags.append(not dominated)
    return flags


def style_for(row: dict) -> dict:
    label = row["display_label"]
    if label == "RS-MR":
        return {"color": "#059669", "marker": "*", "size": 220, "zorder": 6}
    if label == "Muon":
        return {"color": "#111827", "marker": "D", "size": 90, "zorder": 5}
    if label == "AdamW":
        return {"color": "#b45309", "marker": "s", "size": 90, "zorder": 5}
    if row["family"] == "baseline":
        return {"color": "#9ca3af", "marker": "o", "size": 60, "zorder": 3}
    return {"color": "#67b7dc", "marker": "o", "size": 70, "zorder": 4}


def annotate(ax, row: dict, x_key: str, dx: float, dy: float) -> None:
    ax.annotate(
        row["display_label"],
        xy=(row[x_key], row["final_val_bpb"]),
        xytext=(dx, dy),
        textcoords="offset points",
        fontsize=10,
        color="#111827",
    )


def plot_panel(ax, rows: list[dict], x_key: str, xlabel: str, title: str) -> None:
    flags = pareto_flags(rows, x_key)
    for row, is_pareto in zip(rows, flags):
        style = style_for(row)
        alpha = 1.0 if is_pareto or row["display_label"] in {"RS-MR", "Muon", "AdamW"} else 0.55
        ax.scatter(
            row[x_key],
            row["final_val_bpb"],
            c=style["color"],
            marker=style["marker"],
            s=style["size"],
            zorder=style["zorder"],
            alpha=alpha,
            edgecolors="white",
            linewidths=0.8,
        )

    pareto_rows = [row for row, flag in zip(rows, flags) if flag]
    pareto_rows = sorted(pareto_rows, key=lambda row: row[x_key])
    ax.plot(
        [row[x_key] for row in pareto_rows],
        [row["final_val_bpb"] for row in pareto_rows],
        color="#374151",
        linewidth=1.6,
        linestyle="--",
        alpha=0.9,
        zorder=2,
    )

    for row in rows:
        if row["display_label"] == "RS-MR":
            annotate(ax, row, x_key, 10, -2)
        elif row["display_label"] == "Muon":
            annotate(ax, row, x_key, 10, 10)
        elif row["display_label"] == "AdamW":
            annotate(ax, row, x_key, 10, -4)

    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel("Final Validation Loss (BPB)", fontsize=11)
    ax.set_title(title, fontsize=12, pad=10)
    ax.grid(True, alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def main() -> None:
    rows = load_rows()
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.8))
    plt.style.use("seaborn-v0_8-whitegrid")

    plot_panel(
        axes[0],
        rows,
        "opt_state_mem_mb",
        "Optimizer State Memory (MB)",
        "Pareto View by Optimizer-State Memory",
    )
    plot_panel(
        axes[1],
        rows,
        "peak_vram_mb",
        "Peak VRAM (MB)",
        "Pareto View by Peak VRAM",
    )

    handles = [
        plt.Line2D([0], [0], marker="*", color="w", markerfacecolor="#059669", markersize=13, label="RS-MR"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#111827", markersize=8, label="Muon"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#b45309", markersize=8, label="AdamW"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#67b7dc", markersize=7, label="Other discovered"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#9ca3af", markersize=7, label="Other baselines"),
        plt.Line2D([0], [0], color="#374151", linestyle="--", linewidth=1.6, label="Pareto frontier"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02), fontsize=10)
    fig.suptitle("nanochat d21 native top-16 optimizer comparison", fontsize=14, y=1.07)
    fig.tight_layout()

    OUT_PREFIX.parent.mkdir(parents=True, exist_ok=True)
    png_path = OUT_PREFIX.with_suffix(".png")
    pdf_path = OUT_PREFIX.with_suffix(".pdf")
    fig.savefig(png_path, dpi=400, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"saved_png={png_path}")
    print(f"saved_pdf={pdf_path}")


if __name__ == "__main__":
    main()
