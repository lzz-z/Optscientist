"""
原生超参基准 —— 三合一图表
  图1: 困惑度 vs 显存  Pareto 前沿
  图2: 困惑度 vs 收敛速度 Pareto 前沿
  图3: 学习曲线 (val_ppl vs tokens)
数据来源: out-native-*/results_*.json
离群点: val_ppl > 10
"""

import json, glob
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D

REPO = Path(__file__).parent
OUTLIER_PPL = 10.0

NEW_OPTS = {"opt1", "opt2", "opt3", "opt5"}

NAMES = {
    "adamw":  "AdamW",
    "adam":   "Adam",
    "lion":   "Lion",
    "muon":   "Muon",
    "sophia": "Sophia",
    "sgd":    "SGD",
    "opt1":   "Opt1 (OrthoMomentum)",
    "opt2":   "Opt2 (ShampooAdaptive)",
    "opt3":   "Opt3 (CurvatureSign)",
    "opt5":   "Opt5 (CurvatureClip)",
}

COLORS = {
    "adamw":  "#4878CF",
    "adam":   "#6B9BD2",
    "lion":   "#6ACC65",
    "muon":   "#56A0B2",
    "sophia": "#A0A0A0",
    "sgd":    "#BBBBBB",
    "opt1":   "#D65F5F",
    "opt2":   "#B47CC7",
    "opt3":   "#E8A838",
    "opt5":   "#77BEDB",
}

# 原生超参标注（用于图例）
HP_NOTE = {
    "adamw":  "lr=1e-3, β₂=0.95",
    "adam":   "lr=1e-3, β₂=0.95, wd=0",
    "lion":   "lr=1e-4, wd=1.0",
    "muon":   "lr=0.02, mom=0.95",
    "sophia": "lr=1e-3, ρ=3e-4",
    "sgd":    "lr=1e-2, mom=0.9",
    "opt1":   "lr=1e-3, β₂=0.99",
    "opt2":   "lr=3e-4, β₂=0.999",
    "opt3":   "lr=1e-3, β₂=0.99",
    "opt5":   "lr=1e-3, β₂=0.99",
}


def load_all():
    files = sorted(glob.glob(str(REPO / "out-native-*/results_*.json")))
    records = []
    for f in files:
        d = json.load(open(f))
        ppl = d["final_val_perplexity"]
        mem = d.get("peak_memory_gb")
        name = d["optimizer"]
        if ppl > OUTLIER_PPL:
            print(f"  [OUTLIER] {name}: val_ppl={ppl:.2f}")
            continue
        hist = d.get("val_ppl_history", [])
        hist_d = {h["iter"]: h["val_ppl"] for h in hist}
        init_ppl = hist_d.get(0, 72.0)
        total_tok = d.get("total_tokens") or (
            d["total_iters"] * d.get("config", {}).get("batch_size", 64)
            * d.get("config", {}).get("block_size", 256))
        total_Mtok = total_tok / 1e6
        speed = (init_ppl - ppl) / total_Mtok
        records.append({
            "name":     name,
            "label":    NAMES.get(name, name),
            "hp_note":  HP_NOTE.get(name, ""),
            "kind":     "new" if name in NEW_OPTS else "baseline",
            "val_ppl":  ppl,
            "mem":      mem,
            "speed":    speed,
            "elapsed":  d.get("elapsed_s", 0),
            "history":  hist,
        })
    return records


def pareto_mask(records, x_fn, y_fn, x_better="max", y_better="min"):
    """x_better: 'max' 越大越好; y_better: 'min' 越小越好"""
    n = len(records)
    dom = [False] * n
    for i in range(n):
        xi, yi = x_fn(records[i]), y_fn(records[i])
        for j in range(n):
            if i == j:
                continue
            xj, yj = x_fn(records[j]), y_fn(records[j])
            x_ok = (xj >= xi) if x_better == "max" else (xj <= xi)
            y_ok = (yj <= yi) if y_better == "min" else (yj >= yi)
            x_str = (xj > xi) if x_better == "max" else (xj < xi)
            y_str = (yj < yi) if y_better == "min" else (yj > yi)
            if x_ok and y_ok and (x_str or y_str):
                dom[i] = True
                break
    return [not d for d in dom]


def draw_pareto_step(ax, records, mask, x_key, y_key, x_asc=True):
    """绘制阶梯型 Pareto 前沿线"""
    pts = sorted(
        [(r[x_key], r[y_key]) for r, m in zip(records, mask) if m],
        key=lambda p: p[0] if x_asc else -p[0],
    )
    if len(pts) < 2:
        return
    px, py = zip(*pts)
    sx, sy = [px[0]], [py[0]]
    for i in range(1, len(px)):
        sx.append(px[i]); sy.append(sy[-1])
        sx.append(px[i]); sy.append(py[i])
    ax.plot(sx, sy, "k--", lw=1.3, alpha=0.45, zorder=2)


def scatter_opts(ax, records, x_key, y_key, pareto):
    for r, pm in zip(records, pareto):
        c  = COLORS.get(r["name"], "#999")
        mk = "*" if pm else ("D" if r["kind"] == "new" else "o")
        sz = 300 if pm else 130
        ec = "black" if pm else "#444"
        ew = 1.8 if pm else 0.7
        ax.scatter(r[x_key], r[y_key], s=sz, c=c, marker=mk,
                   edgecolors=ec, linewidths=ew, zorder=5 if pm else 3, alpha=0.93)


def label_opts(ax, records, x_key, y_key, offsets_dict):
    for r in records:
        dx, dy = offsets_dict.get(r["name"], (0.001, 0.03))
        ax.annotate(
            r["label"],
            (r[x_key], r[y_key]),
            xytext=(r[x_key] + dx, r[y_key] + dy),
            fontsize=8,
            color="#111",
            ha="left", va="bottom",
            path_effects=[pe.withStroke(linewidth=2.5, foreground="white")],
        )


def make_legend(ax):
    elems = [
        Line2D([0],[0], marker="o", color="w", markerfacecolor="#4878CF",
               markersize=9, label="Classic Baseline"),
        Line2D([0],[0], marker="D", color="w", markerfacecolor="#D65F5F",
               markersize=9, label="DSL-Designed (new)"),
        Line2D([0],[0], marker="*", color="w", markerfacecolor="gold",
               markeredgecolor="k", markersize=13, label="Pareto Optimal"),
        Line2D([0],[0], ls="--", color="k", alpha=0.5, label="Pareto Frontier"),
    ]
    ax.legend(handles=elems, fontsize=8.5, loc="upper right")


def main():
    print("=" * 65)
    records = load_all()
    if not records:
        print("找不到数据，请先运行 run_native_benchmark.py")
        return

    pm_mem   = pareto_mask(records, lambda r: -r["val_ppl"], lambda r: -r["mem"],
                           x_better="max", y_better="max")   # min ppl, min mem
    pm_speed = pareto_mask(records, lambda r: r["speed"],    lambda r: r["val_ppl"],
                           x_better="max", y_better="min")

    for i, r in enumerate(records):
        r["p_mem"]   = pm_mem[i]
        r["p_speed"] = pm_speed[i]

    # 控制台汇总
    print(f"\n{'#':<4}{'优化器':<26}{'类型':<6}{'PPL':<8}{'显存GB':<9}{'速度ppl/Mtok':<16}{'elapsed'}")
    print("-" * 75)
    for i, r in enumerate(sorted(records, key=lambda x: x["val_ppl"]), 1):
        pm = ("M" if r["p_mem"] else " ") + ("S" if r["p_speed"] else " ")
        print(f"#{i:<3}{r['label']:<26}{'NEW' if r['kind']=='new' else 'base':<6}"
              f"{r['val_ppl']:<8.3f}{r['mem'] or 0:<9.4f}{r['speed']:<16.4f}"
              f"{r['elapsed']:.0f}s  [{pm}]")
    print("  [M]=Pareto-optimal on PPL-mem  [S]=Pareto-optimal on PPL-speed")

    # ══════════════════════════════════════════════════════════════════════
    # 图1: PPL vs 显存
    # ══════════════════════════════════════════════════════════════════════
    valid_mem = [r for r in records if r["mem"] is not None]
    if valid_mem:
        fig1, ax1 = plt.subplots(figsize=(9.5, 6.5))
        pm1 = [r["p_mem"] for r in valid_mem]
        scatter_opts(ax1, valid_mem, "mem", "val_ppl", pm1)
        draw_pareto_step(ax1, valid_mem, pm1, "mem", "val_ppl", x_asc=True)
        offsets1 = {
            "adamw": ( 0.002, -0.08), "adam":  ( 0.002,  0.04),
            "lion":  (-0.015, -0.08), "muon":  ( 0.002,  0.04),
            "sophia":( 0.002,  0.04), "sgd":   ( 0.002,  0.04),
            "opt1":  (-0.015, -0.08), "opt2":  ( 0.002,  0.04),
            "opt3":  ( 0.002, -0.10), "opt5":  ( 0.002,  0.04),
        }
        label_opts(ax1, valid_mem, "mem", "val_ppl", offsets1)
        make_legend(ax1)
        ax1.set_xlabel("Peak GPU Memory (GB, lower is better)", fontsize=11)
        ax1.set_ylabel("Final Validation Perplexity (lower is better)", fontsize=11)
        ax1.set_title(
            "Pareto Frontier: Memory Efficiency vs. Final Quality\n"
            "Native hyperparameters per optimizer  |  batch=64, block=256, 5000 iters",
            fontsize=11.5, pad=9)
        ax1.grid(True, alpha=0.3, ls="--")
        xs = [r["mem"] for r in valid_mem]
        ys = [r["val_ppl"] for r in valid_mem]
        ax1.set_xlim(min(xs)-0.02, max(xs)+0.06)
        ax1.set_ylim(min(ys)-0.2,  max(ys)+0.5)
        plt.tight_layout()
        p1 = REPO / "native_pareto_mem.png"
        plt.savefig(p1, dpi=150, bbox_inches="tight"); plt.close()
        print(f"\n[图1] PPL vs 显存: {p1}")

    # ══════════════════════════════════════════════════════════════════════
    # 图2: PPL vs 收敛速度
    # ══════════════════════════════════════════════════════════════════════
    fig2, ax2 = plt.subplots(figsize=(9.5, 6.5))
    pm2 = [r["p_speed"] for r in records]
    scatter_opts(ax2, records, "speed", "val_ppl", pm2)
    draw_pareto_step(ax2, records, pm2, "speed", "val_ppl", x_asc=True)
    offsets2 = {
        "adamw": ( 0.001, -0.08), "adam":  ( 0.001,  0.05),
        "lion":  (-0.003, -0.08), "muon":  ( 0.001,  0.05),
        "sophia":( 0.001,  0.05), "sgd":   ( 0.001,  0.05),
        "opt1":  ( 0.001, -0.10), "opt2":  (-0.003,  0.05),
        "opt3":  ( 0.001, -0.10), "opt5":  ( 0.001,  0.05),
    }
    label_opts(ax2, records, "speed", "val_ppl", offsets2)
    make_legend(ax2)
    ax2.set_xlabel("Convergence Speed  (ΔPPl per million tokens, higher is faster)", fontsize=11)
    ax2.set_ylabel("Final Validation Perplexity (lower is better)", fontsize=11)
    ax2.set_title(
        "Pareto Frontier: Convergence Speed vs. Final Quality\n"
        "Native hyperparameters per optimizer  |  batch=64, block=256, 5000 iters",
        fontsize=11.5, pad=9)
    ax2.grid(True, alpha=0.3, ls="--")
    plt.tight_layout()
    p2 = REPO / "native_pareto_speed.png"
    plt.savefig(p2, dpi=150, bbox_inches="tight"); plt.close()
    print(f"[图2] PPL vs 速度: {p2}")

    # ══════════════════════════════════════════════════════════════════════
    # 图3: 学习曲线
    # ══════════════════════════════════════════════════════════════════════
    if any(r["history"] for r in records):
        fig3, ax3 = plt.subplots(figsize=(12, 6.5))
        for r in sorted(records, key=lambda x: x["val_ppl"]):
            hist = r["history"]
            if not hist:
                continue
            xs = [h["tokens"]/1e6 for h in hist]
            ys = [h["val_ppl"]    for h in hist]
            c  = COLORS.get(r["name"], "#999")
            ls = "-"  if r["kind"] == "new" else "--"
            lw = 2.0  if r["kind"] == "new" else 1.5
            lbl = f"{r['label']}  ({r['hp_note']})"
            ax3.plot(xs, ys, color=c, ls=ls, lw=lw, alpha=0.85,
                     label=lbl, marker="o", markersize=3, markevery=2)
            # 标注终点 PPL
            ax3.annotate(f"{ys[-1]:.2f}", (xs[-1], ys[-1]),
                         xytext=(1, 0), textcoords="offset points",
                         fontsize=7.5, color=c,
                         path_effects=[pe.withStroke(linewidth=2, foreground="white")])

        ax3.set_xlabel("Tokens Processed (millions)", fontsize=12)
        ax3.set_ylabel("Validation Perplexity (lower is better)", fontsize=12)
        ax3.set_title(
            "Learning Curves — Native Hyperparameters per Optimizer\n"
            "(batch=64, block=256, 5000 iters, Shakespeare-char)",
            fontsize=12)
        ax3.set_xlim(left=0)
        ax3.set_ylim(bottom=3.5, top=min(12, max(r["val_ppl"] for r in records) + 0.5))
        ax3.legend(fontsize=8, ncol=2, loc="upper right")
        ax3.grid(True, alpha=0.3, ls="--")
        plt.tight_layout()
        p3 = REPO / "native_learning_curves.png"
        plt.savefig(p3, dpi=150, bbox_inches="tight"); plt.close()
        print(f"[图3] 学习曲线:   {p3}")


if __name__ == "__main__":
    main()
