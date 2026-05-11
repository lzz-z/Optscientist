"""
plot_convergence_pareto.py

用现有数据计算收敛速度，画帕累托前沿图（双子图）：

左图：全部优化器
  X = PPL drop rate = (SGD_ppl - val_ppl) / total_Mtokens
      衡量每百万 token 压低多少困惑度，越高越快
  Y = final val perplexity（越低越好）
  Pareto 最优 = 右下角（快 + 好）

右图：仅新 DSL 优化器（有 elapsed_s 精确数据）
  X = ms / iteration（越低越快）
  Y = final val perplexity（越低越好）
  Pareto 最优 = 左下角（快 + 好）
"""

import json, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from pathlib import Path

REPO = Path(__file__).resolve().parent

# ─── DSL 优化器元信息 ──────────────────────────────────────────────────────────
DSL_META = {
    "opt1": ("MuonMomentum",    "Muon",        "polar(EMA(g))"),
    "opt2": ("ShampooAdaptive", "Shampoo",      "L⁻½ M R⁻½"),
    "opt3": ("SophiaSign",      "Sophia×Lion",  "sign(m)/clip(h,γ)"),
    "opt4": ("HybridNorm",      "Hybrid",       "(m/‖m‖)·(m/√m²)"),
    "opt5": ("CurvatureSign",   "Sophia×Lion",  "sign(m)/(clip(h,γ)+ε)"),
    "opt6": ("MatrixNormGrad",  "Muon",         "polar(G)/‖polar(G)‖"),
}

BASELINE_COLOR = {
    "adamw": "#1f77b4", "adam": "#ff7f0e", "muon": "#9467bd",
    "lion":  "#2ca02c", "sophia": "#8c564b", "sgd": "#7f7f7f",
}
NEW_COLOR = {
    "opt1": "#e6194b", "opt2": "#3cb44b", "opt3": "#4363d8",
    "opt4": "#f58231", "opt5": "#0077b6", "opt6": "#dc143c",
}
BASELINE_MARKER = {
    "adamw": "o", "adam": "s", "muon": "D",
    "lion":  "^", "sophia": "v", "sgd": "p",
}
NEW_MARKER = {
    "opt1": "*", "opt2": "P", "opt3": "h",
    "opt4": "X", "opt5": "d", "opt6": "8",
}

# ─── 1. 数据加载 ───────────────────────────────────────────────────────────────
def load_data():
    CLASSIC = {"adamw", "adam", "muon", "lion", "sophia", "sgd"}

    # 新优化器 elapsed_s
    tr_path = REPO / "agent" / "training_results.json"
    elapsed = {r["name"]: r["elapsed_s"]
               for r in json.loads(tr_path.read_text())} if tr_path.exists() else {}

    rows = {}

    # Baselines
    for name in CLASSIC:
        p = REPO / f"out-speedrun-{name}" / f"results_{name}.json"
        if not p.exists(): continue
        d = json.loads(p.read_text())
        cfg = d.get("config", {})
        iters = d["total_iters"]
        bs    = cfg.get("batch_size", 12)
        bl    = cfg.get("block_size", 256)
        rows[name] = {
            "label":      name.upper(),
            "val_ppl":    d["final_val_perplexity"],
            "train_ppl":  d["final_train_perplexity"],
            "total_tok":  iters * bs * bl,
            "iters":      iters,
            "ms_iter":    None,
            "is_new":     False,
        }

    # New DSL optimizers
    for p in sorted(REPO.glob("out-cmp-opt*/results_*.json")):
        d = json.loads(p.read_text())
        opt = d["optimizer"]
        cfg = d.get("config", {})
        iters = d["total_iters"]
        bs    = cfg.get("batch_size", 64)
        bl    = cfg.get("block_size", 256)
        e     = elapsed.get(opt)
        ms_it = e / iters * 1000 if e else None
        meta  = DSL_META.get(opt, (opt, "?", "?"))
        rows[opt] = {
            "label":     meta[0],
            "family":    meta[1],
            "formula":   meta[2],
            "val_ppl":   d["final_val_perplexity"],
            "train_ppl": d["final_train_perplexity"],
            "total_tok": iters * bs * bl,
            "iters":     iters,
            "ms_iter":   ms_it,
            "elapsed_s": e,
            "is_new":    True,
        }

    # SGD 作为 ppl 降幅参考基线（最差的稳定优化器）
    sgd_ppl = rows["sgd"]["val_ppl"] if "sgd" in rows else 11.786
    for r in rows.values():
        r["ppl_drop_rate"] = (sgd_ppl - r["val_ppl"]) / (r["total_tok"] / 1e6)
        r["tokens_Mtok"]   = r["total_tok"] / 1e6

    return rows, sgd_ppl

# ─── 2. 帕累托前沿计算 ────────────────────────────────────────────────────────
def pareto_front_2d(pts):
    """pts: [(x, y, key), ...]  x越高越好，y越低越好"""
    result = []
    for i, (xi, yi, ki) in enumerate(pts):
        dominated = any(
            xj >= xi and yj <= yi and (xj > xi or yj < yi)
            for j, (xj, yj, kj) in enumerate(pts) if i != j
        )
        if not dominated:
            result.append((xi, yi, ki))
    return sorted(result)  # sort by x


def pareto_front_ms(pts):
    """pts: [(ms, ppl, key), ...]  ms越低越好，ppl越低越好"""
    result = []
    for i, (xi, yi, ki) in enumerate(pts):
        dominated = any(
            xj <= xi and yj <= yi and (xj < xi or yj < yi)
            for j, (xj, yj, kj) in enumerate(pts) if i != j
        )
        if not dominated:
            result.append((xi, yi, ki))
    return sorted(result)


# ─── 3. 绘图 ──────────────────────────────────────────────────────────────────
def plot(rows, sgd_ppl):
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    fig.patch.set_facecolor("#f8f9fa")
    for ax in axes:
        ax.set_facecolor("white")
        ax.grid(True, alpha=0.2, ls="--", zorder=0)

    # ════════════════════════════════════════════════════════
    # 左图：全量对比  X=PPL_drop_rate  Y=val_ppl
    # ════════════════════════════════════════════════════════
    ax1 = axes[0]

    all_pts = []

    for key, r in rows.items():
        x = r["ppl_drop_rate"]
        y = r["val_ppl"]
        is_new = r["is_new"]

        if is_new:
            color  = NEW_COLOR.get(key, "#888")
            marker = NEW_MARKER.get(key, "*")
            size   = 350
            zorder = 6
            lw     = 1.8
        else:
            color  = BASELINE_COLOR.get(key, "#444")
            marker = BASELINE_MARKER.get(key, "o")
            size   = 180
            zorder = 4
            lw     = 1.2

        ax1.scatter(x, y, color=color, marker=marker,
                    s=size, edgecolors="black", linewidths=lw,
                    zorder=zorder, alpha=0.90)

        # 注释标签
        offx = 0.01 * max(r2["ppl_drop_rate"] for r2 in rows.values())
        offy = 0.12 if not is_new else -0.30
        ax1.annotate(
            r["label"],
            xy=(x, y), xytext=(x + offx, y + offy),
            fontsize=8.5, fontweight="bold" if is_new else "normal",
            color=color, zorder=zorder + 1,
            arrowprops=dict(arrowstyle="-", color=color, lw=0.5, alpha=0.4),
        )
        all_pts.append((x, y, key))

    # 帕累托前沿（右下方向最优）
    pareto = pareto_front_2d(all_pts)
    if len(pareto) >= 2:
        px = [p[0] for p in pareto]
        py = [p[1] for p in pareto]
        ax1.plot(px, py, "k--", lw=1.8, alpha=0.4, zorder=3,
                 label="Pareto Frontier")
        # 高亮帕累托点
        for px_, py_, pk in pareto:
            is_new = rows[pk]["is_new"]
            c = NEW_COLOR.get(pk, BASELINE_COLOR.get(pk, "k"))
            ax1.scatter(px_, py_, color=c, s=60, marker="o",
                        edgecolors="gold", linewidths=2.5, zorder=8)

    # 最优区标注
    ax1.axhspan(0, 6.0, alpha=0.04, color="green", zorder=0)
    ax1.text(0.99, 0.04,
             "Best: right+low\n(fast convergence +\nlow perplexity)",
             transform=ax1.transAxes, fontsize=9, color="#2d6a2d",
             ha="right", va="bottom",
             bbox=dict(boxstyle="round,pad=0.3", fc="honeydew", alpha=0.7))

    ax1.set_xlabel(
        f"Convergence Speed  [val PPL drop per 1M tokens]  ↑ higher is faster\n"
        f"(reference: SGD val_ppl = {sgd_ppl:.2f})",
        fontsize=11, fontweight="bold")
    ax1.set_ylabel("Validation Perplexity  ↓ lower is better", fontsize=11, fontweight="bold")
    ax1.set_title("Pareto Frontier: Convergence Speed vs. Final Quality\n"
                  "(All optimizers — baselines=1.85M tokens, new=81.9M tokens)",
                  fontsize=12, fontweight="bold", pad=12)

    # 图例
    bl_handles = [
        Line2D([0],[0], marker=BASELINE_MARKER[k], color="w",
               markerfacecolor=BASELINE_COLOR[k], markersize=10,
               markeredgecolor="k", label=k.upper())
        for k in ["adamw","adam","muon","lion","sophia","sgd"]
    ]
    new_handles = [
        mpatches.Patch(fc=NEW_COLOR[k], ec="k", lw=0.7,
                       label=f"{DSL_META[k][0]}  [{DSL_META[k][2]}]")
        for k in ["opt1","opt2","opt3","opt4","opt5","opt6"]
    ]
    leg1 = ax1.legend(handles=bl_handles, title="Baselines (speedrun)",
                      loc="upper left", fontsize=8, title_fontsize=8.5,
                      framealpha=0.9)
    ax1.add_artist(leg1)
    ax1.legend(handles=new_handles, title="DSL New (5000 iter)",
               loc="upper center", fontsize=8, title_fontsize=8.5,
               framealpha=0.9)

    # 添加数据表格（右上角）
    new_rows_data = [(k, r) for k, r in rows.items() if r["is_new"]]
    bl_rows_data  = [(k, r) for k, r in rows.items() if not r["is_new"]]
    all_sorted    = sorted([(k,r) for k,r in rows.items()], key=lambda x: x[1]["val_ppl"])

    table_vals = []
    for rank, (k, r) in enumerate(all_sorted, 1):
        tag = "[NEW]" if r["is_new"] else "     "
        table_vals.append([
            f"{rank}",
            f"{tag} {r['label']}",
            f"{r['val_ppl']:.2f}",
            f"{r['ppl_drop_rate']:.3f}",
            f"{r['tokens_Mtok']:.1f}M",
        ])

    # ════════════════════════════════════════════════════════
    # 右图：新优化器 ms/iter vs val_ppl
    # ════════════════════════════════════════════════════════
    ax2 = axes[1]

    new_ms_pts = []
    for key, r in rows.items():
        if not r["is_new"] or r["ms_iter"] is None:
            continue
        x = r["ms_iter"]
        y = r["val_ppl"]
        color  = NEW_COLOR.get(key, "#888")
        marker = NEW_MARKER.get(key, "*")

        ax2.scatter(x, y, color=color, marker=marker,
                    s=380, edgecolors="black", linewidths=1.8,
                    zorder=6, alpha=0.92)

        # 标注 formula
        offy = -0.35 if y < 10 else 0.4
        ax2.annotate(
            f"{r['label']}\n{r['formula']}\n{x:.1f}ms",
            xy=(x, y), xytext=(x + 0.8, y + offy),
            fontsize=8, color=color, fontweight="bold",
            arrowprops=dict(arrowstyle="-", color=color, lw=0.5, alpha=0.4),
            zorder=7,
        )
        new_ms_pts.append((x, y, key))

    # 帕累托前沿（左下最优）
    pareto_ms = pareto_front_ms(new_ms_pts)
    if len(pareto_ms) >= 2:
        px2 = [p[0] for p in pareto_ms]
        py2 = [p[1] for p in pareto_ms]
        ax2.step(px2, py2, where="post", color="#e6194b", ls="-.", lw=2.2,
                 alpha=0.6, zorder=3, label="Pareto Frontier (DSL)")
        for px_, py_, pk in pareto_ms:
            ax2.scatter(px_, py_, color=NEW_COLOR.get(pk,"k"), s=80,
                        marker="o", edgecolors="gold", linewidths=2.5, zorder=8)

    ax2.set_xlabel("Wall-clock time per iteration  (ms/iter)  ↓ lower is faster\n"
                   "(measured from total elapsed_s / total_iters)",
                   fontsize=11, fontweight="bold")
    ax2.set_ylabel("Validation Perplexity  ↓ lower is better", fontsize=11, fontweight="bold")
    ax2.set_title("DSL New Optimizers: Speed vs. Quality Trade-off\n"
                  "(Pareto optimal = lower-left)",
                  fontsize=12, fontweight="bold", pad=12)

    ax2.text(0.99, 0.04,
             "Best: lower-left\n(fast per iter +\nlow perplexity)",
             transform=ax2.transAxes, fontsize=9, color="#2d2d6a",
             ha="right", va="bottom",
             bbox=dict(boxstyle="round,pad=0.3", fc="#e8e8ff", alpha=0.7))

    # ── 底部数据表 ─────────────────────────────────────────────────────────────
    fig.text(
        0.5, -0.01,
        "  ".join([
            f"{r['label']}(val={r['val_ppl']:.2f}, {r['ppl_drop_rate']:.3f} ppl/Mtok"
            + (f", {r['ms_iter']:.1f}ms/it)" if r['ms_iter'] else ")")
            for k, r in all_sorted
        ]),
        fontsize=7.5, ha="center", color="#555",
        wrap=True,
    )

    # ── 收敛速度排行榜注释 ─────────────────────────────────────────────────────
    speed_sorted = sorted(rows.items(), key=lambda x: -x[1]["ppl_drop_rate"])
    lines = ["Convergence Speed Rank (ppl_drop/Mtok):"]
    for rank, (k, r) in enumerate(speed_sorted, 1):
        tag = "[N]" if r["is_new"] else "   "
        lines.append(f"  {rank}. {tag}{r['label']:<20s}  "
                     f"{r['ppl_drop_rate']:.4f} ppl/Mtok  "
                     f"val_ppl={r['val_ppl']:.3f}")

    print("\n" + "\n".join(lines))

    plt.tight_layout(pad=2.5)
    out = str(REPO / "convergence_pareto.png")
    plt.savefig(out, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"\n[done] saved → {out}")
    return out


# ─── 4. 控制台报告 ────────────────────────────────────────────────────────────
def print_report(rows, sgd_ppl):
    print("\n" + "="*75)
    print(f"{'Rank':<5} {'Optimizer':<22} {'val_ppl':>8} {'conv_speed':>12} {'tokens':>10}  {'ms/iter':>8}")
    print(f"{'':5} {'':22} {'':8} {'(ppl/Mtok)':>12} {'processed':>10}  {'(measured)':>8}")
    print("-"*75)
    all_sorted = sorted(rows.items(), key=lambda x: x[1]["val_ppl"])
    for rank, (k, r) in enumerate(all_sorted, 1):
        tag  = "[NEW]" if r["is_new"] else "     "
        ms   = f"{r['ms_iter']:.1f}" if r["ms_iter"] else " —"
        star = " ★" if rank <= 3 else ""
        print(f"{rank:<5} {tag}{r['label']:<22} {r['val_ppl']:>8.3f}"
              f"  {r['ppl_drop_rate']:>12.4f}  {r['tokens_Mtok']:>7.1f}M"
              f"  {ms:>8}{star}")


if __name__ == "__main__":
    import os; os.chdir(REPO)
    rows, sgd_ppl = load_data()
    print_report(rows, sgd_ppl)
    plot(rows, sgd_ppl)
