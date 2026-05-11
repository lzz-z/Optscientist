"""
Pareto Frontier Comparison (Fair — identical speedrun config for ALL optimizers)
  Left  — Val PPL vs Peak Memory  (Pareto Frontier)
  Right — Train PPL vs Val PPL  (Convergence Quality vs Generalization)
Config: batch=12, grad_accum=40, 600 iters, compile=True
"""

import json, math, os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker
from matplotlib.lines import Line2D

# ── Data ──────────────────────────────────────────────────────────────────────
BASE = Path(os.environ.get("NANOGPT_VISUAL_RESULT_DIR", Path(__file__).resolve().parents[1]))

FILES = {
    "opt1":   BASE / "out-speedrun-opt1" / "results_opt1.json",
    "opt2":   BASE / "out-speedrun-opt2" / "results_opt2.json",
    "opt3":   BASE / "out-speedrun-opt3" / "results_opt3.json",
    "opt4":   BASE / "out-speedrun-opt4" / "results_opt4.json",
    "adam":   BASE / "out-speedrun-adam" / "results_adam.json",
    "adamw":  BASE / "out-speedrun-adamw" / "results_adamw.json",
    "lion":   BASE / "out-speedrun-lion" / "results_lion.json",
    "muon":   BASE / "out-speedrun-muon" / "results_muon.json",
    "sgd":    BASE / "out-speedrun-sgd" / "results_sgd.json",
    "sophia": BASE / "out-speedrun-sophia" / "results_sophia.json",
}

DSL_NOTES = {
    "opt1":   "sign(m)/(sqrt(v)+eps)",
    "opt2":   "(g/||g||)/(sqrt(v)+eps)",
    "opt3":   "m/(h+eps)",
    "opt4":   "diff/(sqrt(v)+eps) [diverged]",
    "adam":   "m/(sqrt(v)+eps)",
    "adamw":  "m/(sqrt(v)+eps)+wd",
    "lion":   "sign(beta1*m+(1-b1)*g)",
    "muon":   "Newton-Schulz ortho",
    "sgd":    "gradient only",
    "sophia": "g/(hess_diag+eps)",
}

NEW_OPTS = ["opt1", "opt2", "opt3", "opt4"]
BASELINE = ["adam", "adamw", "lion", "muon", "sgd", "sophia"]
ALL      = NEW_OPTS + BASELINE

records = {}
for name, path in FILES.items():
    d     = json.load(open(path))
    vppl  = d.get("final_val_perplexity",   math.exp(d["final_val_loss"]))
    tppl  = d.get("final_train_perplexity", math.exp(d["final_train_loss"]))
    mem   = d["peak_memory_gb"]
    records[name] = dict(val_ppl=vppl, train_ppl=tppl, mem=mem)

# ── Pareto frontier (lower x & lower y = better) ─────────────────────────────
def pareto_front(points):
    pts = sorted(points, key=lambda p: (p[0], p[1]))
    front, min_y = [], float("inf")
    for p in pts:
        if p[1] < min_y:
            front.append(p)
            min_y = p[1]
    return front

# ── Styles ────────────────────────────────────────────────────────────────────
NEW_COLORS  = ["#E04B2A", "#F07B3F", "#F5A623", "#8B4513"]
BASE_COLORS = ["#2E86AB", "#48A999", "#6A4C93", "#1B998B", "#A8DADC", "#457B9D"]
NEW_MARKERS  = ["*", "P", "^", "X"]
BASE_MARKERS = ["o", "s", "D", "v", "h", "<"]

def color_of(name):
    if name in NEW_OPTS:
        return NEW_COLORS[NEW_OPTS.index(name)]
    return BASE_COLORS[BASELINE.index(name)]

def marker_of(name):
    if name in NEW_OPTS:
        return NEW_MARKERS[NEW_OPTS.index(name)]
    return BASE_MARKERS[BASELINE.index(name)]

def size_of(name):
    return 240 if name not in ("opt4",) else 130

# ── Canvas ────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(17, 7.5))
fig.patch.set_facecolor("#0F1117")

def style_ax(ax, title, xlabel, ylabel):
    ax.set_facecolor("#1A1D27")
    for sp in ax.spines.values():
        sp.set_color("#444")
    ax.tick_params(colors="#CCC", labelsize=10)
    ax.xaxis.label.set_color("#DDD")
    ax.yaxis.label.set_color("#DDD")
    ax.set_title(title, color="white", fontsize=13, pad=10)
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.grid(True, color="#2A2D3A", linewidth=0.8, linestyle="--", alpha=0.7)

# ═════════════════════════════════════════════════════════════════════════════
# Subplot 1 — Val PPL vs Peak Memory  (Pareto Frontier)
# ═════════════════════════════════════════════════════════════════════════════
ax1 = axes[0]
style_ax(ax1,
    title="Subplot 1 — Val PPL vs Peak Memory  (Pareto Frontier)",
    xlabel="Peak Memory (GB)",
    ylabel="Val Perplexity (PPL)  [lower is better]")

pareto_pts = []

for i, name in enumerate(NEW_OPTS):
    r  = records[name]
    c  = NEW_COLORS[i]
    mk = NEW_MARKERS[i]
    ms = size_of(name)
    ax1.scatter(r["mem"], r["val_ppl"], s=ms, color=c, marker=mk,
                zorder=5, edgecolors="white", linewidths=0.9, alpha=0.93)
    if name != "opt4":
        ax1.annotate(name, (r["mem"], r["val_ppl"]),
                     xytext=(r["mem"] + 0.006, r["val_ppl"] + 0.25),
                     fontsize=9.5, color=c, fontweight="bold",
                     arrowprops=dict(arrowstyle="-", color=c, lw=0.7))
    else:
        ax1.annotate(f"opt4\n(PPL={r['val_ppl']:.1f})",
                     (r["mem"], min(r["val_ppl"], 13.5)),
                     xytext=(r["mem"] - 0.06, 12.5),
                     fontsize=8.5, color=c, fontweight="bold",
                     arrowprops=dict(arrowstyle="->", color=c, lw=0.7))
    pareto_pts.append((r["mem"], r["val_ppl"]))

for i, name in enumerate(BASELINE):
    r  = records[name]
    c  = BASE_COLORS[i]
    mk = BASE_MARKERS[i]
    ax1.scatter(r["mem"], r["val_ppl"], s=130, color=c, marker=mk,
                zorder=5, edgecolors="white", linewidths=0.8, alpha=0.90)
    y_off = -0.55 if r["val_ppl"] < 6 else 0.30
    x_off = 0.005
    ax1.annotate(name, (r["mem"], r["val_ppl"]),
                 xytext=(r["mem"] + x_off, r["val_ppl"] + y_off),
                 fontsize=9.5, color=c, fontweight="bold",
                 arrowprops=dict(arrowstyle="-", color=c, lw=0.7))
    pareto_pts.append((r["mem"], r["val_ppl"]))

# Pareto frontier (exclude opt4)
filtered = [(m, p) for m, p in pareto_pts if p < 14]
front    = pareto_front(filtered)
if len(front) >= 2:
    fx, fy = zip(*front)
    sx, sy = [fx[0]], [fy[0]]
    for j in range(1, len(front)):
        sx.extend([fx[j], fx[j]])
        sy.extend([fy[j-1], fy[j]])
    ax1.plot(sx, sy, color="#FFD700", lw=2.0, ls="--", zorder=4,
             alpha=0.88, label="Pareto Frontier")
    ax1.fill_betweenx(sy, 0, sx, color="#FFD700", alpha=0.05)

# Annotate Pareto frontier nodes
for (px, py) in front[:3]:
    ax1.scatter(px, py, s=90, color="none", edgecolors="#FFD700",
                linewidths=2.0, zorder=6)

# Best region annotation
ax1.annotate("Best zone\n(low PPL + low Mem)",
             xy=(0.434, 4.509), xytext=(0.38, 7.0),
             color="#FFD700", fontsize=8.5, ha="center",
             arrowprops=dict(arrowstyle="->", color="#FFD700", lw=1.0))

ax1.set_ylim(3.5, 14.0)
ax1.set_xlim(0.38, 0.57)

# Legend
new_patch  = mpatches.Patch(color="#F07B3F",
    label="LLM-Designed  (opt1~4)")
base_patch = mpatches.Patch(color="#2E86AB",
    label="Baselines  (adam/adamw/lion/muon/sgd/sophia)")
pareto_ln  = Line2D([0],[0], color="#FFD700", ls="--", lw=2.0,
    label="Pareto Frontier")
ax1.legend(handles=[new_patch, base_patch, pareto_ln],
           facecolor="#22253A", edgecolor="#555", labelcolor="#CCC",
           fontsize=8.5, loc="upper right")

# Config note
ax1.text(0.01, 0.02,
    "Same config: batch=12, grad_accum=40\n600 iters, compile=True, bs*acc=480",
    transform=ax1.transAxes, fontsize=7.5, color="#888", va="bottom",
    bbox=dict(facecolor="#1A1D27", edgecolor="#333", pad=3))

# ═════════════════════════════════════════════════════════════════════════════
# Subplot 2 — Train PPL vs Val PPL  (Convergence Quality vs Generalization)
# ═════════════════════════════════════════════════════════════════════════════
ax2 = axes[1]
style_ax(ax2,
    title="Subplot 2 — Train PPL vs Val PPL  (Convergence vs Generalization)",
    xlabel="Train Perplexity  [lower = faster convergence]",
    ylabel="Val Perplexity  [lower = better generalization]")

# Reference diagonal  (train_ppl == val_ppl → zero gap)
diag_max = 13
ax2.plot([3, diag_max], [3, diag_max], color="#555", lw=1.2, ls=":",
         alpha=0.7, zorder=1, label="Train PPL = Val PPL  (zero gap)")

for i, name in enumerate(NEW_OPTS):
    r  = records[name]
    c  = NEW_COLORS[i]
    mk = NEW_MARKERS[i]
    ms = size_of(name)
    # draw a light line to diagonal to show gap
    ax2.plot([r["train_ppl"], r["train_ppl"]], [r["train_ppl"], r["val_ppl"]],
             color=c, lw=1.0, ls="--", alpha=0.4, zorder=2)
    ax2.scatter(r["train_ppl"], r["val_ppl"], s=ms, color=c, marker=mk,
                zorder=5, edgecolors="white", linewidths=0.9, alpha=0.93)
    if name != "opt4":
        ax2.annotate(name, (r["train_ppl"], r["val_ppl"]),
                     xytext=(r["train_ppl"] + 0.08, r["val_ppl"] + 0.25),
                     fontsize=9.5, color=c, fontweight="bold",
                     arrowprops=dict(arrowstyle="-", color=c, lw=0.7))
    else:
        ax2.annotate("opt4", (min(r["train_ppl"], 12.5), min(r["val_ppl"], 13.5)),
                     xytext=(11, 12.2),
                     fontsize=8.5, color=c, fontweight="bold",
                     arrowprops=dict(arrowstyle="->", color=c, lw=0.7))

for i, name in enumerate(BASELINE):
    r  = records[name]
    c  = BASE_COLORS[i]
    mk = BASE_MARKERS[i]
    ax2.plot([r["train_ppl"], r["train_ppl"]], [r["train_ppl"], r["val_ppl"]],
             color=c, lw=1.0, ls="--", alpha=0.4, zorder=2)
    ax2.scatter(r["train_ppl"], r["val_ppl"], s=130, color=c, marker=mk,
                zorder=5, edgecolors="white", linewidths=0.8, alpha=0.90)
    y_off = -0.55 if r["val_ppl"] < 6 else 0.30
    ax2.annotate(name, (r["train_ppl"], r["val_ppl"]),
                 xytext=(r["train_ppl"] + 0.08, r["val_ppl"] + y_off),
                 fontsize=9.5, color=c, fontweight="bold",
                 arrowprops=dict(arrowstyle="-", color=c, lw=0.7))

# Best-convergence zone highlight
ax2.fill_between([3.0, 3.5], [3.0, 3.0], [5.2, 5.2],
                  color="#FFD700", alpha=0.07, zorder=1)
ax2.text(3.25, 5.35, "Best-convergence\nzone", color="#FFD700",
         fontsize=8, ha="center", style="italic")

ax2.set_xlim(2.8, 13.0)
ax2.set_ylim(3.5, 14.0)

diag_line = Line2D([0],[0], color="#555", ls=":", lw=1.2,
    label="Train PPL = Val PPL  (zero overfit)")
gap_line  = Line2D([0],[0], color="#888", ls="--", lw=0.8,
    label="Vertical gap = generalization gap")
ax2.legend(handles=[new_patch, base_patch, diag_line, gap_line],
           facecolor="#22253A", edgecolor="#555", labelcolor="#CCC",
           fontsize=8.5, loc="lower right")

# Arrows to show "good" direction
ax2.annotate("", xy=(2.85, 3.55), xytext=(3.5, 4.5),
             arrowprops=dict(arrowstyle="->", color="#AAA", lw=1.0))
ax2.text(3.55, 4.5, "Better", color="#AAA", fontsize=8.5, style="italic")

# ── Overall title ─────────────────────────────────────────────────────────────
fig.suptitle(
    "Optimizer Comparison — LLM-Designed vs Baselines  (Fair Evaluation)\n"
    "Shakespeare-Char GPT  |  6-layer 384-embd  |  Identical config: "
    "bs=12, grad_accum=40, 600 iters, compile=True",
    color="white", fontsize=13, fontweight="bold", y=1.01)

# ── Data table ────────────────────────────────────────────────────────────────
rows  = ["{:<10} {:>9} {:>10} {:>9}  {:<22} {}".format(
    "Optimizer","Val PPL","Train PPL","Mem(GB)","Type","DSL / Notes")]
rows += ["-" * 80]
for name in ALL:
    r    = records[name]
    kind = "LLM-Designed" if name in NEW_OPTS else "Baseline"
    rows.append("{:<10} {:>9.3f} {:>10.3f} {:>9.3f}  {:<22} {}".format(
        name, r["val_ppl"], r["train_ppl"], r["mem"], kind, DSL_NOTES.get(name,"")))

fig.text(0.01, -0.30, "\n".join(rows),
         transform=fig.transFigure,
         family="monospace", fontsize=7.5, color="#AAAAAA",
         verticalalignment="top",
         bbox=dict(boxstyle="round,pad=0.5", facecolor="#1A1D27",
                   edgecolor="#444", alpha=0.9))

plt.tight_layout(rect=[0, 0.0, 1, 1.0])
out_path = f"{BASE}/agent/pareto_comparison.png"
plt.savefig(out_path, dpi=150, bbox_inches="tight",
            facecolor=fig.get_facecolor())
print(f"Saved: {out_path}")
