"""
理论显存 vs 最终困惑度 Pareto 前沿

X 轴: 优化器状态理论显存 (MB, fp32)
      = 存储动量/二阶矩/矩阵因子所需的额外 GPU 内存
      不含激活值、梯度、模型参数本身

理论值来自:
  模型: 6L, 6H, n_embd=384, bias=False, vocab=65
  总参数: 10,745,088
  2D 参数: 26 个张量, 10,740,096 个元素
  Shampoo L 因子: 23,957,633 个元素
  Shampoo R 因子: 17,104,896 个元素

各优化器状态:
  SGD(无动量)    = 0            = 0.0 MB
  Lion/Muon/Opt1 = 1×P          = 43.0 MB   (1 个动量缓存)
  AdamW/Adam     = 2×P          = 86.0 MB   (exp_avg + exp_avg_sq)
  Sophia/Opt3/5  = 2×P          = 86.0 MB   (momentum m + hessian h)
  SGD+mom        = 1×P          = 43.0 MB
  Opt2(Shampoo)  = 1×P + L + R  = 207.2 MB  (M + left/right Kronecker)
"""

import json, glob
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

REPO = Path(__file__).parent

# ── 理论优化器状态元素数 (fp32 = 4 bytes/elem) ──────────────────────────────
TOTAL_PARAMS  = 10_745_088   # 模型总参数量
SHAMPOO_L     = 23_957_633   # 所有 2D 参数的 L 矩阵元素总数
SHAMPOO_R     = 17_104_896   # 所有 2D 参数的 R 矩阵元素总数

def mb(n_elem: int) -> float:
    """fp32 元素数 → MB"""
    return n_elem * 4 / 1e6

# 每个优化器的理论状态显存 (MB)
THEORY_MB = {
    "sgd":    mb(TOTAL_PARAMS * 1),                          # 含 momentum
    "muon":   mb(TOTAL_PARAMS * 1),
    "lion":   mb(TOTAL_PARAMS * 1),
    "opt1":   mb(TOTAL_PARAMS * 1),
    "adamw":  mb(TOTAL_PARAMS * 2),
    "adam":   mb(TOTAL_PARAMS * 2),
    "sophia": mb(TOTAL_PARAMS * 2),
    "opt3":   mb(TOTAL_PARAMS * 2),
    "opt5":   mb(TOTAL_PARAMS * 2),
    "opt2":   mb(TOTAL_PARAMS + SHAMPOO_L + SHAMPOO_R),
}

# 每个优化器存储的状态说明
STATE_DESC = {
    "sgd":    "1 state\n(momentum)",
    "muon":   "1 state\n(momentum)",
    "lion":   "1 state\n(momentum)",
    "opt1":   "1 state\n(M ortho.)",
    "adamw":  "2 states\n(m, v)",
    "adam":   "2 states\n(m, v)",
    "sophia": "2 states\n(m, h)",
    "opt3":   "2 states\n(m, h)",
    "opt5":   "2 states\n(m, h)",
    "opt2":   "3 states\n(M, L, R)",
}

NAMES = {
    "adamw":  "AdamW",
    "adam":   "Adam",
    "lion":   "Lion",
    "muon":   "Muon",
    "sophia": "Sophia",
    "sgd":    "SGD",
    "opt1":   "Opt1\n(OrthoMomentum)",
    "opt2":   "Opt2\n(ShampooAdaptive)",
    "opt3":   "Opt3\n(CurvatureSign)",
    "opt5":   "Opt5\n(CurvatureClip)",
}

COLORS = {
    "adamw":  "#4878CF",
    "adam":   "#6B9BD2",
    "lion":   "#6ACC65",
    "muon":   "#56A0B2",
    "sophia": "#999999",
    "sgd":    "#BBBBBB",
    "opt1":   "#D65F5F",
    "opt2":   "#B47CC7",
    "opt3":   "#E8A838",
    "opt5":   "#77BEDB",
}

NEW_OPTS = {"opt1", "opt2", "opt3", "opt5"}
OUTLIER_PPL = 10.0


def load_results():
    files = sorted(glob.glob(str(REPO / "out-native-*/results_*.json")))
    records = []
    for f in files:
        d = json.load(open(f))
        name = d["optimizer"]
        ppl  = d["final_val_perplexity"]
        if ppl > OUTLIER_PPL:
            print(f"  [OUTLIER] {name}: ppl={ppl:.2f}")
            continue
        if name not in THEORY_MB:
            continue
        records.append({
            "name":     name,
            "label":    NAMES.get(name, name),
            "kind":     "new" if name in NEW_OPTS else "baseline",
            "val_ppl":  ppl,
            "state_mb": THEORY_MB[name],
            "state_desc": STATE_DESC[name],
        })
    return records


def pareto_mask(records):
    """minimize state_mb AND minimize val_ppl"""
    n = len(records)
    dom = [False] * n
    for i in range(n):
        for j in range(n):
            if i == j: continue
            if (records[j]["state_mb"] <= records[i]["state_mb"] and
                    records[j]["val_ppl"] <= records[i]["val_ppl"] and
                    (records[j]["state_mb"] < records[i]["state_mb"] or
                     records[j]["val_ppl"] < records[i]["val_ppl"])):
                dom[i] = True
                break
    return [not d for d in dom]


def main():
    records = load_results()
    if not records:
        print("找不到 out-native-*/results_*.json，请先运行 run_native_benchmark.py")
        return

    pm = pareto_mask(records)
    for i, r in enumerate(records):
        r["pareto"] = pm[i]

    # 控制台汇总
    print(f"\n{'#':<4}{'优化器':<24}{'类型':<6}{'PPL':<8}{'状态MB':<10}{'Pareto'}")
    print("-" * 55)
    for i, r in enumerate(sorted(records, key=lambda x: (x["state_mb"], x["val_ppl"])), 1):
        p = "[*]" if r["pareto"] else ""
        k = "NEW" if r["kind"] == "new" else "base"
        print(f"#{i:<3}{r['label'].replace(chr(10),' '):<24}{k:<6}{r['val_ppl']:<8.3f}{r['state_mb']:<10.1f}{p}")

    # ── 绘图 ─────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(11, 7))

    # ── 背景：三个状态组的竖向分区 ───────────────────────────────────────
    group_bounds = [
        (0,    55,  "0 states\n(SGD)",          "#F5F5F5"),
        (55,  130,  "1 state\n43 MB (fp32)",     "#EEF4FF"),
        (130, 175,  "2 states\n86 MB (fp32)",    "#FFF8EE"),
        (175, 240,  "3 states\n207 MB (fp32)",   "#F5F0FF"),
    ]
    for x0, x1, label, color in group_bounds:
        ax.axvspan(x0, x1, alpha=0.35, color=color, zorder=0)
        ax.text((x0+x1)/2, ax.get_ylim()[1] if ax.get_ylim()[1] != 1.0 else 8.5,
                label, ha="center", va="top", fontsize=8, color="#666666",
                transform=ax.get_xaxis_transform())

    # ── 散点 ─────────────────────────────────────────────────────────────
    # 同一 state_mb 的点水平抖动以避免重叠
    jitter_map: dict[float, list] = {}
    for r in records:
        jitter_map.setdefault(r["state_mb"], []).append(r)

    for state_mb, grp in jitter_map.items():
        n = len(grp)
        offsets = np.linspace(-(n-1)*2.5, (n-1)*2.5, n)
        for r, dx in zip(
                sorted(grp, key=lambda x: x["val_ppl"]), offsets):
            x = state_mb + dx
            r["plot_x"] = x
            c  = COLORS.get(r["name"], "#999")
            mk = "*" if r["pareto"] else ("D" if r["kind"] == "new" else "o")
            sz = 350 if r["pareto"] else 140
            ec = "black" if r["pareto"] else "#444"
            ew = 1.8 if r["pareto"] else 0.7
            zo = 6 if r["pareto"] else 4

            ax.scatter(x, r["val_ppl"], s=sz, c=c, marker=mk,
                       edgecolors=ec, linewidths=ew, zorder=zo, alpha=0.93)

    # ── 标注 ─────────────────────────────────────────────────────────────
    label_off = {
        "sgd":    ( 2,  0.12), "lion":  (-18, -0.18),
        "muon":   ( 2,  0.10), "opt1":  (-18,  0.10),
        "adamw":  ( 2,  0.10), "adam":  ( 2, -0.18),
        "sophia": (-18, 0.10), "opt3":  ( 2, -0.18),
        "opt5":   ( 2,  0.10), "opt2":  ( 2,  0.10),
    }
    for r in records:
        dx, dy = label_off.get(r["name"], (2, 0.08))
        ax.annotate(
            r["label"],
            (r["plot_x"], r["val_ppl"]),
            xytext=(r["plot_x"] + dx, r["val_ppl"] + dy),
            fontsize=8.2, color="#111",
            ha="left", va="bottom",
            path_effects=[pe.withStroke(linewidth=2.5, foreground="white")],
        )

    # ── Pareto 前沿线 & 支配区域 ──────────────────────────────────────────
    pf = sorted([(r["plot_x"], r["val_ppl"]) for r in records if r["pareto"]])
    if pf:
        # 从 Pareto 最优点向右/向下画支配区域
        px0, py0 = pf[0]  # 如果只有 Lion 一个点
        # 向右延伸水平线（表示"此 PPL 以上、此内存以右均被支配"）
        ax.plot([px0, 230], [py0, py0], "k--", lw=1.5, alpha=0.45, zorder=3)
        # 向左延伸到 y 轴
        ax.plot([0, px0], [py0, py0], "k--", lw=1.5, alpha=0.45, zorder=3,
                label="Pareto Frontier")
        # 支配区域阴影（右下角：更多内存 OR 更高 PPL）
        from matplotlib.patches import Rectangle
        ymax_plot = ax.get_ylim()[1] if ax.get_ylim()[1] != 1.0 else 9.0
        # 填充 Lion 右侧 + 上方区域（被 Lion 支配的区域）
        ax.fill_betweenx([py0, ymax_plot], px0, 230,
                         alpha=0.07, color="red", zorder=1, label="_nolegend_")
        ax.annotate(
            "← dominated by Lion\n   (more memory, worse PPL)",
            xy=(150, py0 + 0.3),
            fontsize=8, color="#CC4444", style="italic", ha="center",
        )

        # 多个 Pareto 点时画阶梯
        if len(pf) >= 2:
            px, py = zip(*pf)
            sx, sy = [px[0]], [py[0]]
            for i in range(1, len(px)):
                sx += [px[i], px[i]]
                sy += [sy[-1], py[i]]
            ax.plot(sx, sy, "k--", lw=1.5, alpha=0.45, zorder=3)

    # ── 坐标轴 & 样式 ────────────────────────────────────────────────────
    ax.set_xlabel(
        "Optimizer State Memory — Theoretical (MB, fp32)\n"
        "= extra GPU memory to store momentum / 2nd-moment / matrix factors",
        fontsize=11,
    )
    ax.set_ylabel("Final Validation Perplexity  (lower is better)", fontsize=11)
    ax.set_title(
        "Pareto Frontier: Optimizer State Memory vs. Final Quality\n"
        "Theoretical memory  ·  Native hyperparameters  ·  10.65 M-param GPT  ·  Shakespeare-char",
        fontsize=11.5, pad=10,
    )

    ax.set_xlim(-5, 240)
    # 设置 x 轴刻度在三组中心
    ax.set_xticks([0, 43, 86, 207])
    ax.set_xticklabels(["0\n(no state)", "43\n(1 state)", "86\n(2 states)", "207\n(Shampoo\nL+R)"],
                       fontsize=9)

    ys = [r["val_ppl"] for r in records]
    ax.set_ylim(min(ys) - 0.25, max(ys) + 0.80)

    # ── 图例 ─────────────────────────────────────────────────────────────
    leg = [
        Line2D([0],[0], marker="o", color="w", markerfacecolor="#4878CF",
               markersize=9,  label="Classic Baseline"),
        Line2D([0],[0], marker="D", color="w", markerfacecolor="#D65F5F",
               markersize=9,  label="DSL-Designed (new)"),
        Line2D([0],[0], marker="*", color="w", markerfacecolor="gold",
               markeredgecolor="k", markersize=14, label="Pareto Optimal"),
        Line2D([0],[0], ls="--", color="k", alpha=0.5, label="Pareto Frontier"),
    ]
    ax.legend(handles=leg, fontsize=9, loc="upper right")
    ax.grid(True, alpha=0.25, ls="--", axis="y")

    # 背景分区标注（在 ylim 确定后重新加）
    ymax = ax.get_ylim()[1]
    for x0, x1, label, _ in group_bounds:
        ax.text((x0+x1)/2, ymax - 0.05, label,
                ha="center", va="top", fontsize=8, color="#777",
                fontstyle="italic")

    plt.tight_layout()
    out = REPO / "theory_pareto.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"\n图片已保存: {out}")


if __name__ == "__main__":
    main()
