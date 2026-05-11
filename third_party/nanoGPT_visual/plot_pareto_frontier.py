"""
plot_pareto_frontier.py

对比六个 DSL 自动设计优化器与经典 baseline，绘制帕累托前沿图。
X 轴：Peak GPU Memory (GB)
Y 轴：Validation Perplexity（越低越好）
帕累托前沿：左下角方向为最优
"""

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from pathlib import Path

# ─── 路径 ──────────────────────────────────────────────────────────────────────
REPO = Path(__file__).resolve().parent

# ─── DSL 优化器元信息 ──────────────────────────────────────────────────────────
# opt编号 → (显示名, DSL 设计简述, 家族)
DSL_META = {
    "opt1": ("MuonMomentum",   "polar(EMA(g))",                      "Muon"),
    "opt2": ("ShampooAdaptive","L⁻¹/² M R⁻¹/²",                     "Shampoo"),
    "opt3": ("SophiaSign",     "sign(m)/clip(h,γ)",                  "Sophia×Lion"),
    "opt4": ("HybridNorm",     "(m/‖m‖)·(m/√(m²))",                 "Hybrid"),
    "opt5": ("CurvatureSign",  "sign(m)/(clip(h,γ)+ε)",              "Sophia×Lion"),
    "opt6": ("MatrixNormGrad", "polar(G)/‖polar(G)‖",                "Muon"),
}

# ─── 颜色 & 标记方案 ───────────────────────────────────────────────────────────
FAMILY_COLOR = {
    "Baseline":     "#555555",
    "Muon":         "#e6194b",
    "Shampoo":      "#3cb44b",
    "Sophia×Lion":  "#4363d8",
    "Hybrid":       "#f58231",
    "Adam":         "#555555",
}

OPT_MARKER = {
    # baselines
    "adamw":  ("o",  "#1f77b4", "AdamW",   "Baseline"),
    "adam":   ("s",  "#ff7f0e", "Adam",    "Baseline"),
    "muon":   ("D",  "#9467bd", "Muon*",   "Baseline"),
    "lion":   ("^",  "#2ca02c", "Lion*",   "Baseline"),
    "sophia": ("v",  "#8c564b", "Sophia*", "Baseline"),
    "sgd":    ("p",  "#7f7f7f", "SGD",     "Baseline"),
    # new DSL optimizers
    "opt1":   ("*",  "#e6194b", DSL_META["opt1"][0], DSL_META["opt1"][2]),
    "opt2":   ("P",  "#3cb44b", DSL_META["opt2"][0], DSL_META["opt2"][2]),
    "opt3":   ("h",  "#4363d8", DSL_META["opt3"][0], DSL_META["opt3"][2]),
    "opt4":   ("X",  "#f58231", DSL_META["opt4"][0], DSL_META["opt4"][2]),
    "opt5":   ("d",  "#0077b6", DSL_META["opt5"][0], DSL_META["opt5"][2]),
    "opt6":   ("8",  "#e63946", DSL_META["opt6"][0], DSL_META["opt6"][2]),
}

# ─── 数据加载 ──────────────────────────────────────────────────────────────────
def load_all() -> list[dict]:
    """
    加载训练结果 JSON，明确来源规则：
    - out-cmp-opt*/results_*.json         ← DSL 新优化器（5000 iter 公平对比）
    - out-speedrun-{adamw,adam,muon,...}  ← 经典 baseline（speedrun 600 iter）
    其他目录（out-shakespeare-char-*, out-speedrun-opt*）跳过，避免数据重复。
    """
    CLASSIC_BASELINES = {"adamw", "adam", "muon", "lion", "sophia", "sgd"}
    rows = []

    for json_path in sorted(REPO.glob("out-*/results_*.json")):
        dir_name = json_path.parent.name  # e.g. "out-cmp-opt1"

        # ── 只接受两类目录 ────────────────────────────────────────────────────
        is_new      = dir_name.startswith("out-cmp-opt")
        is_baseline = (dir_name.startswith("out-speedrun-") and
                       any(f"out-speedrun-{b}" == dir_name for b in CLASSIC_BASELINES))
        if not is_new and not is_baseline:
            continue

        try:
            d = json.loads(json_path.read_text())
        except Exception as e:
            print(f"[warn] skip {json_path}: {e}")
            continue

        opt   = d.get("optimizer", "").lower().strip()
        ppl   = d.get("final_val_perplexity")
        mem   = d.get("peak_memory_gb")
        loss  = d.get("final_val_loss")
        iters = d.get("total_iters", "?")

        if ppl is None or mem is None:
            continue
        if opt not in OPT_MARKER:
            continue

        rows.append({
            "opt":         opt,
            "ppl":         float(ppl),
            "mem":         float(mem),
            "val_loss":    float(loss) if loss else None,
            "iters":       iters,
            "is_new":      is_new,
            "is_baseline": is_baseline,
            "src":         json_path.name,
        })
        tag = "NEW" if is_new else "BASELINE"
        print(f"  loaded  {opt:20s}  ppl={ppl:.3f}  mem={mem:.3f} GB  ({tag})")

    return rows


# ─── 帕累托前沿计算 ────────────────────────────────────────────────────────────
def pareto_front(points: list[tuple]) -> list[tuple]:
    """
    points: [(x, y, idx), ...]  x=mem, y=ppl，均越小越好
    返回帕累托最优点列表，按 x 排序。
    """
    pareto = []
    for i, (xi, yi, ii) in enumerate(points):
        dominated = False
        for j, (xj, yj, _) in enumerate(points):
            if i == j:
                continue
            if xj <= xi and yj <= yi and (xj < xi or yj < yi):
                dominated = True
                break
        if not dominated:
            pareto.append((xi, yi, ii))
    return sorted(pareto)


# ─── 主绘图 ────────────────────────────────────────────────────────────────────
def plot(rows: list[dict], out_path: str = "pareto_frontier.png"):
    if not rows:
        print("[error] no data to plot")
        return

    fig, axes = plt.subplots(1, 2, figsize=(20, 8),
                             gridspec_kw={"width_ratios": [3, 1]})
    ax = axes[0]

    # ── 按来源分组 ────────────────────────────────────────────────────────────
    new_rows      = [r for r in rows if r["is_new"]]
    baseline_rows = [r for r in rows if r["is_baseline"]]

    all_points = []
    annotated  = []

    # ── 绘制所有点 ────────────────────────────────────────────────────────────
    for r in rows:
        key = r["opt"]
        if key not in OPT_MARKER:
            continue
        marker, color, label, family = OPT_MARKER[key]
        is_new = r["is_new"]

        size      = 320 if is_new else 160
        edgecolor = "black" if is_new else "#666666"
        lw        = 1.8   if is_new else 1.0
        zorder    = 5     if is_new else 3
        alpha     = 0.92  if is_new else 0.70

        sc = ax.scatter(r["mem"], r["ppl"],
                        marker=marker, color=color, s=size,
                        edgecolors=edgecolor, linewidths=lw,
                        zorder=zorder, alpha=alpha,
                        label=f"{label}  (ppl={r['ppl']:.2f})")

        all_points.append((r["mem"], r["ppl"], len(all_points)))
        annotated.append(r)

        # 标注名称
        dx = 0.012
        dy = -0.25 if is_new else 0.15
        ax.annotate(
            label,
            xy=(r["mem"], r["ppl"]),
            xytext=(r["mem"] + dx, r["ppl"] + dy),
            fontsize=8.5 if is_new else 7.5,
            fontweight="bold" if is_new else "normal",
            color=color,
            arrowprops=dict(arrowstyle="-", color=color, lw=0.6, alpha=0.5),
            zorder=zorder + 1,
        )

    # ── 帕累托前沿（全部点） ──────────────────────────────────────────────────
    pareto = pareto_front(all_points)
    if len(pareto) >= 2:
        px = [p[0] for p in pareto]
        py = [p[1] for p in pareto]
        ax.plot(px, py, "k--", lw=1.6, alpha=0.45, zorder=2,
                label="Pareto Frontier (all)")

    # ── 仅新优化器的帕累托前沿 ────────────────────────────────────────────────
    new_pts = [(r["mem"], r["ppl"], i) for i, r in enumerate(annotated) if r["is_new"]]
    pareto_new = pareto_front(new_pts)
    if len(pareto_new) >= 2:
        px = [p[0] for p in pareto_new]
        py = [p[1] for p in pareto_new]
        ax.plot(px, py, color="#e6194b", ls="-.", lw=2.0, alpha=0.55, zorder=2,
                label="Pareto Frontier (DSL new)")

    # ── 装饰 ──────────────────────────────────────────────────────────────────
    ax.set_xlabel("Peak GPU Memory (GB)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Validation Perplexity  ↓ lower is better", fontsize=13, fontweight="bold")
    ax.set_title(
        "Optimizer Search: DSL-Designed vs Classic Baselines\n"
        "Pareto Frontier  (lower-left = better)",
        fontsize=15, fontweight="bold", pad=14,
    )
    ax.grid(True, alpha=0.25, ls="--")

    # 强调 best region
    ax.axhspan(ymin=ax.get_ylim()[0] if ax.get_ylim()[0] > 0 else 0,
               ymax=6.0, alpha=0.04, color="green", zorder=0)
    ax.text(0.01, 0.03, "★ Optimal region\n  (low ppl + low mem)",
            transform=ax.transAxes, fontsize=9, color="green",
            verticalalignment="bottom",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="honeydew", alpha=0.6))

    # 分组图例
    legend_new      = [mpatches.Patch(facecolor=OPT_MARKER[f"opt{i}"][1],
                                       label=f"opt{i}: {DSL_META[f'opt{i}'][0]}  [{DSL_META[f'opt{i}'][1]}]")
                        for i in range(1, 7)]
    legend_baseline = [Line2D([0], [0], marker=OPT_MARKER[k][0],
                               color="w", markerfacecolor=OPT_MARKER[k][1],
                               markersize=9, markeredgecolor="k",
                               label=f"{OPT_MARKER[k][2]}")
                        for k in ["adamw", "adam", "muon", "lion", "sophia", "sgd"]]

    leg1 = ax.legend(handles=legend_new, title="DSL New Optimizers",
                     loc="upper left", fontsize=8.5, title_fontsize=9,
                     framealpha=0.9, bbox_to_anchor=(0.0, 1.0))
    ax.add_artist(leg1)
    ax.legend(handles=legend_baseline, title="Classic Baselines",
              loc="upper right", fontsize=8.5, title_fontsize=9,
              framealpha=0.9)

    ax.set_ylim(bottom=max(0, min(r["ppl"] for r in rows) - 1))

    # ── 右侧排行榜表格 ────────────────────────────────────────────────────────
    ax2 = axes[1]
    ax2.axis("off")

    all_sorted = sorted(rows, key=lambda r: r["ppl"])
    table_data = []
    for rank, r in enumerate(all_sorted, 1):
        key = r["opt"]
        label = OPT_MARKER.get(key, ("?", "#000", key, ""))[2]
        tag   = "[NEW]" if r["is_new"] else "     "
        table_data.append([
            f"{rank}",
            f"{tag} {label}",
            f"{r['ppl']:.2f}",
            f"{r['mem']:.2f}",
        ])

    col_labels = ["Rank", "Optimizer", "Val PPL", "Mem(GB)"]
    tbl = ax2.table(
        cellText=table_data,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1.25, 1.55)

    # 新优化器行高亮
    for row_idx, r in enumerate(all_sorted, 1):
        if r["is_new"]:
            color = OPT_MARKER.get(r["opt"], ("?", "#cccccc"))[1]
            for col in range(4):
                tbl[(row_idx, col)].set_facecolor(color + "33")  # 20% opacity

    ax2.set_title("Leaderboard\n([NEW] = DSL-designed optimizer)",
                  fontsize=10, fontweight="bold", pad=8)

    # ── 注释说明 ──────────────────────────────────────────────────────────────
    note = (
        "Note: Baselines from speedrun (600 iter);\n"
        "DSL new optimizers from 5000-iter run.\n"
        "Memory reflects full training batch size."
    )
    fig.text(0.01, 0.01, note, fontsize=7.5, color="#666666",
             verticalalignment="bottom")

    plt.tight_layout(rect=[0, 0.03, 1, 1])
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    print(f"\n[done] saved → {out_path}")

    # ── 控制台摘要 ────────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print(f"{'Rank':<5} {'Optimizer':<22} {'Val PPL':>9} {'Mem GB':>8}  Tag")
    print("-"*60)
    for rank, r in enumerate(all_sorted, 1):
        key   = r["opt"]
        label = OPT_MARKER.get(key, ("?", "#000", key))[2]
        tag   = "[NEW]" if r["is_new"] else "     "
        star  = " ★" if rank <= 3 else ""
        print(f"{rank:<5} {label:<22} {r['ppl']:>9.3f} {r['mem']:>8.3f}  {tag}{star}")

    pareto_names = [annotated[p[2]]["opt"] for p in pareto]
    print("\nPareto-optimal optimizers (all):",
          [OPT_MARKER.get(k, ("?","?",k))[2] for k in pareto_names])


# ─── 入口 ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import os
    os.chdir(REPO)
    print("Loading training results...")
    rows = load_all()
    print(f"\nTotal: {len(rows)} data points "
          f"({sum(r['is_new'] for r in rows)} new, "
          f"{sum(r['is_baseline'] for r in rows)} baseline)\n")
    plot(rows, out_path=str(REPO / "pareto_frontier.png"))
