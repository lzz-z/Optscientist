"""
公平 Pareto 曲线 + 学习曲线

所有优化器在完全相同条件下训练:
  batch=64, block=256, max_iters=5000, lr=1e-3

图1 (fair_pareto.png) —— Pareto 散点图
  X轴: 收敛速度 = (ppl@0 - ppl@final) / total_Mtok  [ppl/Mtok，越高越快]
  Y轴: 最终验证困惑度 [越低越好]
  辅助坐标: 每轮迭代计算开销 (ms/iter) 用气泡大小表示

图2 (learning_curves.png) —— 学习曲线
  X轴: 已处理 token 数 (Mtok)
  Y轴: 验证集困惑度
"""

import json
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe

REPO = Path(__file__).parent

BASELINES = ["adamw", "adam", "lion", "muon", "sophia", "sgd"]
NEW_OPTS  = ["opt1", "opt2", "opt3", "opt5"]

# 离群点阈值（val_ppl 超过该值视为离群，不展示）
OUTLIER_PPL = 8.0

NAMES = {
    "adamw": "AdamW",
    "adam":  "Adam",
    "lion":  "Lion",
    "muon":  "Muon",
    "sophia":"Sophia",
    "sgd":   "SGD",
    "opt1":  "Opt1 (OrthoMomentum)",
    "opt2":  "Opt2 (ShampooAdaptive)",
    "opt3":  "Opt3 (CurvatureSign)",
    "opt5":  "Opt5 (CurvatureClip)",
}


def load_result(name: str) -> dict | None:
    result_file = REPO / f"out-bench-{name}" / f"results_{name}.json"
    if not result_file.exists():
        print(f"  [SKIP] {name}: 找不到 {result_file}")
        return None
    with open(result_file) as f:
        return json.load(f)


def get_ppl_at(history_dict: dict, target_iter: int) -> float | None:
    """从迭代->PPL 字典中获取最近的 PPL"""
    if target_iter in history_dict:
        return history_dict[target_iter]
    # 找最近的
    iters = sorted(history_dict.keys())
    candidates = [i for i in iters if i <= target_iter]
    if candidates:
        return history_dict[candidates[-1]]
    return None


def compute_record(name: str, data: dict) -> dict | None:
    val_ppl = data["final_val_perplexity"]
    if val_ppl > OUTLIER_PPL:
        return None

    total_tokens = data.get("total_tokens") or (
        data["total_iters"]
        * data.get("config", {}).get("batch_size", 64)
        * data.get("config", {}).get("block_size", 256)
    )
    total_Mtok = total_tokens / 1e6
    elapsed_s  = data.get("elapsed_s") or 0.0

    history = data.get("val_ppl_history", [])
    hist_dict = {h["iter"]: h["val_ppl"] for h in history}

    initial_ppl = hist_dict.get(0, 72.41)
    # 收敛速度：总训练期间每 Mtok 降低的 PPL
    speed = (initial_ppl - val_ppl) / total_Mtok  # ppl/Mtok

    # 计算开销：ms/iter
    ms_per_iter = (elapsed_s * 1000 / data["total_iters"]) if elapsed_s > 0 else None

    return {
        "name":        name,
        "label":       NAMES.get(name, name),
        "kind":        "new" if name in NEW_OPTS else "baseline",
        "val_ppl":     val_ppl,
        "speed":       speed,
        "initial_ppl": initial_ppl,
        "total_Mtok":  total_Mtok,
        "elapsed_s":   elapsed_s,
        "ms_per_iter": ms_per_iter,
        "history":     history,
        "hist_dict":   hist_dict,
    }


def is_pareto_optimal(records, x_key="speed", y_key="val_ppl"):
    """speed 越高越好, val_ppl 越低越好"""
    n = len(records)
    dominated = [False] * n
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if (records[j][x_key] >= records[i][x_key] and
                    records[j][y_key] <= records[i][y_key] and
                    (records[j][x_key] > records[i][x_key] or
                     records[j][y_key] < records[i][y_key])):
                dominated[i] = True
                break
    return [not d for d in dominated]


# ── 颜色方案 ──────────────────────────────────────────────────────────────────
COLORS = {
    "adamw":  "#4878CF",
    "lion":   "#6ACC65",
    "opt1":   "#D65F5F",
    "opt2":   "#B47CC7",
    "opt3":   "#C4AD66",
    "opt5":   "#77BEDB",
}

def get_color(name):
    return COLORS.get(name, "#999999")


def main():
    print("=" * 65)
    print("加载数据并计算指标...")

    records = []
    for name in BASELINES + NEW_OPTS:
        data = load_result(name)
        if data is None:
            continue
        rec = compute_record(name, data)
        if rec is None:
            print(f"  [OUTLIER] {name}: val_ppl={data['final_val_perplexity']:.1f} > {OUTLIER_PPL}, 跳过")
            continue
        records.append(rec)

    if not records:
        print("没有找到数据，请先运行 run_fair_benchmark.py")
        return

    pareto_mask = is_pareto_optimal(records)
    for i, r in enumerate(records):
        r["pareto"] = pareto_mask[i]

    # ── 汇总表 ────────────────────────────────────────────────────────────────
    print(f"\n{'='*65}")
    header = f"{'#':<4}{'优化器':<28}{'类别':<8}{'最终PPL':<10}{'速度(ppl/Mtok)':<18}{'ms/iter':<10}Pareto"
    print(header)
    print("-" * 80)
    sorted_recs = sorted(records, key=lambda r: r["val_ppl"])
    for i, r in enumerate(sorted_recs, 1):
        ms_s = f"{r['ms_per_iter']:.1f}" if r["ms_per_iter"] else "N/A"
        p_s  = "[*]" if r["pareto"] else ""
        kind = "NEW" if r["kind"] == "new" else "base"
        print(f"#{i:<3}{r['label']:<28}{kind:<8}{r['val_ppl']:<10.3f}{r['speed']:<18.4f}{ms_s:<10}{p_s}")

    # ════════════════════════════════════════════════════════════════════════
    # 图1: Pareto 散点图
    # ════════════════════════════════════════════════════════════════════════
    fig, ax = plt.subplots(figsize=(10, 6.5))

    # 气泡大小 → ms/iter（计算开销）
    ms_vals = [r["ms_per_iter"] or 30 for r in records]
    ms_min, ms_max = min(ms_vals), max(ms_vals)
    size_scale = lambda ms: 80 + 380 * (ms - ms_min) / max(ms_max - ms_min, 1)

    for r in records:
        color  = get_color(r["name"])
        ms     = r["ms_per_iter"] or 30
        sz     = size_scale(ms)
        marker = "*" if r["pareto"] else ("D" if r["kind"] == "new" else "o")
        edge   = "k" if r["pareto"] else "#555555"
        ew     = 1.5 if r["pareto"] else 0.6
        zo     = 6 if r["pareto"] else 4

        ax.scatter(r["speed"], r["val_ppl"],
                   s=sz, c=color, marker=marker,
                   edgecolors=edge, linewidths=ew, zorder=zo, alpha=0.92)

        # 标签（偏移避免遮挡）
        offsets = {
            "adamw": (-0.001,  0.06),
            "lion":  (-0.001,  0.06),
            "opt1":  ( 0.0005,-0.09),
            "opt2":  ( 0.0005, 0.04),
            "opt3":  ( 0.0005,-0.09),
            "opt5":  (-0.002,  0.04),
        }
        dx, dy = offsets.get(r["name"], (0.0005, 0.04))
        ax.annotate(
            r["label"],
            (r["speed"], r["val_ppl"]),
            xytext=(r["speed"] + dx, r["val_ppl"] + dy),
            fontsize=8.5, color="#111111",
            ha="left", va="bottom",
            path_effects=[pe.withStroke(linewidth=2, foreground="white")],
        )

    # Pareto 前沿阶梯线
    pareto_pts = sorted([(r["speed"], r["val_ppl"]) for r in records if r["pareto"]])
    if len(pareto_pts) > 1:
        px, py = zip(*pareto_pts)
        sx, sy = [], []
        for i_, (x, y) in enumerate(zip(px, py)):
            if i_ > 0:
                sx.append(x); sy.append(sy[-1])
            sx.append(x); sy.append(y)
        ax.plot(sx, sy, "k--", lw=1.2, alpha=0.45, zorder=2, label="Pareto frontier")

    # 坐标轴
    ax.set_xlabel("Convergence Speed  (ΔPPl per million tokens, higher is faster)",
                  fontsize=11)
    ax.set_ylabel("Final Validation Perplexity  (lower is better)", fontsize=11)
    ax.set_title(
        "Optimizer Pareto Frontier: Convergence Speed vs. Final Quality\n"
        "Fair comparison — identical conditions (batch=64, block=256, 5 000 iters, Shakespeare-char)",
        fontsize=11.5, pad=10,
    )

    # 图例
    leg_elems = [
        Line2D([0],[0], marker="o", color="w", markerfacecolor="#4878CF",
               markersize=9, label="Classic Baseline"),
        Line2D([0],[0], marker="D", color="w", markerfacecolor="#D65F5F",
               markersize=9, label="DSL-Designed (new)"),
        Line2D([0],[0], marker="*", color="w", markerfacecolor="gold",
               markeredgecolor="k", markersize=13, label="Pareto Optimal"),
        Line2D([0],[0], ls="--", color="k", alpha=0.5, label="Pareto Frontier"),
    ]
    # 气泡大小图例
    for ms_val, lbl in [(ms_min, f"{ms_min:.0f} ms/iter"), (ms_max, f"{ms_max:.0f} ms/iter")]:
        leg_elems.append(
            Line2D([0],[0], marker="o", color="w", markerfacecolor="#aaaaaa",
                   markeredgecolor="#555555",
                   markersize=np.sqrt(size_scale(ms_val)) * 0.5,
                   label=lbl)
        )

    ax.legend(handles=leg_elems, fontsize=8.5, loc="lower right")
    ax.grid(True, alpha=0.3, ls="--")

    plt.tight_layout()
    out1 = REPO / "fair_pareto.png"
    plt.savefig(out1, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n[图1] Pareto 散点图: {out1}")

    # ════════════════════════════════════════════════════════════════════════
    # 图2: 学习曲线
    # ════════════════════════════════════════════════════════════════════════
    has_hist = any(r["history"] for r in records)
    if has_hist:
        fig2, ax2 = plt.subplots(figsize=(11, 6))

        for r in records:
            hist = r["history"]
            if not hist:
                continue
            xs = [h["tokens"] / 1e6 for h in hist]  # Mtok
            ys = [h["val_ppl"]      for h in hist]
            color = get_color(r["name"])
            ls = "-" if r["kind"] == "new" else "--"
            lw = 2.0 if r["kind"] == "new" else 1.5
            alpha = 1.0 if r["kind"] == "new" else 0.75

            ax2.plot(xs, ys, color=color, ls=ls, lw=lw, alpha=alpha,
                     label=r["label"], marker="o", markersize=3, markevery=2)

        ax2.set_xlabel("Tokens Processed (millions)", fontsize=12)
        ax2.set_ylabel("Validation Perplexity (lower is better)", fontsize=12)
        ax2.set_title(
            "Learning Curves — All Optimizers Under Identical Conditions\n"
            "(batch=64, block=256, 5 000 iters, Shakespeare-char)",
            fontsize=12,
        )
        ax2.set_xlim(left=0)
        ax2.set_ylim(bottom=3.5)
        ax2.legend(fontsize=9, ncol=2, loc="upper right")
        ax2.grid(True, alpha=0.3, ls="--")

        # 标注最终 PPL
        for r in records:
            hist = r["history"]
            if not hist:
                continue
            last = hist[-1]
            ax2.annotate(
                f"{last['val_ppl']:.2f}",
                (last['tokens'] / 1e6, last['val_ppl']),
                xytext=(1.5, 0),
                textcoords="offset points",
                fontsize=7.5,
                color=get_color(r["name"]),
            )

        plt.tight_layout()
        out2 = REPO / "learning_curves.png"
        plt.savefig(out2, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"[图2] 学习曲线:   {out2}")


if __name__ == "__main__":
    main()
