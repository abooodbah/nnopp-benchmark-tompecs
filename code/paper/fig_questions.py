"""Fig. 1: three questions a speedup ranking leaves open,
each answered by one small chart of measured values.

Drawn at print size (18.1 cm wide), so the scale to the page is 1.0.
Every plotted number is in the paper:
  (a) ranks of the four CPU libraries at 112 workers on Lonestar6, steady-state and
      complete-session time (full order in generated/tab_cpu_perf.tex
      and NUMBERS.json cpu_p112.Lonestar6_*.rank_*).
  (b) data parallelism's native share per run on each GPU platform.
  (c) GPU energy per token on eight Stampede3 H100 GPUs against one, over the training
      steps: 1/PPSE_ss = 1/0.82 and 1/0.85.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "paper_values", "figures", "fig_questions.pdf")
os.makedirs(os.path.dirname(OUT), exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "stix",
    "font.size": 10,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.7,
    "axes.edgecolor": "#4D4D4D",
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
})

GRAY = "#BBBBBB"
PERF = "#0072B2"
PORT = "#009E73"
SUST = "#CC79A7"
INK = "#222222"
FS = 10  # body-text size; the figure prints at 1:1

CM = 1 / 2.54
W, H = 18.1 * CM, 6.0 * CM
fig = plt.figure(figsize=(W, H))


def title(ax_x, text_dim, color, question, letter):
    """Panel title: letter, dimension name in its color, then the question."""
    y = 0.955
    t1 = fig.text(ax_x, y, "(%s) " % letter, fontsize=FS, fontweight="bold",
                  color=INK, ha="left", va="top")
    fig.canvas.draw()
    bb = t1.get_window_extent().transformed(fig.transFigure.inverted())
    t2 = fig.text(bb.x1, y, text_dim + ": ", fontsize=FS, fontweight="bold",
                  color=color, ha="left", va="top")
    fig.canvas.draw()
    bb = t2.get_window_extent().transformed(fig.transFigure.inverted())
    fig.text(bb.x1, y, question, fontsize=FS, fontweight="bold",
             color=INK, ha="left", va="top")


# ---------------------------------------------------------------- (a)
# Rank by speedup (same order as by time at 112 workers), highest first, Lonestar6, 112 workers.
ranks = {  # library: (rank on training rounds, rank on whole job)
    "Loky": (1, 1),
    "Ray": (2, 4),
    "Dask": (3, 3),
    "Threading": (4, 2),
}
axa = fig.add_axes([0.095, 0.17, 0.12, 0.53])
for lib, (r0, r1) in ranks.items():
    hi = lib == "Ray"
    c = PERF if hi else GRAY
    axa.plot([0, 1], [r0, r1], color=c, lw=2.4 if hi else 1.3,
             marker="o", ms=4.5 if hi else 3.5, zorder=3 if hi else 2,
             solid_capstyle="round")
    w = "bold" if hi else "normal"
    tc = PERF if hi else INK
    axa.text(-0.07, r0, lib, ha="right", va="center", fontsize=FS, color=tc, fontweight=w)
    axa.text(1.07, r1, lib, ha="left", va="center", fontsize=FS, color=tc, fontweight=w)
axa.set_xlim(-0.02, 1.02)
axa.set_ylim(4.45, 0.55)
axa.set_xticks([0, 1])
axa.set_xticklabels(["Steady-state\ntiming", "End-to-end\ntiming"], fontsize=FS)
axa.set_yticks([])
for s in ("left", "right", "top"):
    axa.spines[s].set_visible(False)
axa.tick_params(axis="x", length=0, pad=3)
fig.text(0.155, 0.77, "Four CPU libraries ranked\nby speedup, highest at top", fontsize=FS, color=INK,
         ha="center", va="center")
title(0.012, "Performance", PERF, "Does the gain\nlast the whole job?", "a")

# ---------------------------------------------------------------- (b)
# Native share per run of data parallelism on each GPU platform.
plats = ["DeepSpeed H100", "Lonestar6", "Stampede3 H100", "PVC"]
share = [1.00, 0.95, 0.55, 0.49]
axb = fig.add_axes([0.425, 0.23, 0.175, 0.50])
ys = list(range(len(plats)))
axb.barh(ys, [1] * len(ys), height=0.62, color="white", edgecolor=PORT,
         linewidth=0.8, linestyle=(0, (3, 2)), zorder=1)
axb.barh(ys, share, height=0.62, color=PORT, edgecolor=PORT, linewidth=0.8, zorder=2)
for y, v in zip(ys, share):
    axb.text(0.03, y, "%.2f" % v, ha="left", va="center", fontsize=FS, color="white",
             fontweight="bold")
# y runs from 3.5 (bottom) to -0.95 (top); the bars end at -0.5, a fraction 4.0/4.45 up.
axb.axvline(0.75, color=INK, lw=0.9, ls=(0, (1, 1.5)), zorder=3, ymin=0.0, ymax=4.0 / 4.45)
axb.axvline(1.0, color=INK, lw=0.9, ls=(0, (3, 2)), zorder=3, ymin=0.0, ymax=4.0 / 4.45)
axb.text(0.74, -0.62, "Mean 0.75", ha="right", va="bottom", fontsize=FS, color=INK)
axb.text(1.0, -0.62, "Ideal", ha="left", va="bottom", fontsize=FS, color=INK)
axb.set_yticks(ys)
axb.set_yticklabels(plats, fontsize=FS)
axb.set_ylim(len(ys) - 0.5, -0.95)
axb.set_xlim(0, 1.0)
axb.set_xticks([0, 0.5, 1])
axb.set_xticklabels(["0", "0.5", "1"], fontsize=FS)
axb.tick_params(axis="y", length=0, pad=3)
axb.tick_params(axis="x", length=2.5, pad=2)
for s in ("right", "top", "left"):
    axb.spines[s].set_visible(False)
axb.set_xlabel("Share of data-parallel runs that\nsucceeded with default settings", fontsize=FS, labelpad=2)
title(0.305, "Portability", PORT, "Does the method\nrun on the user’s system?", "b")

# ---------------------------------------------------------------- (c)
# GPU energy per token over the training steps, eight GPUs against one GPU.
rows = ["One GPU", "FSDP2, eight GPUs", "JAX, eight GPUs"]
vals = [1.00, 1 / 0.82, 1 / 0.85]
cols = [GRAY, SUST, SUST]
axc = fig.add_axes([0.80, 0.23, 0.115, 0.50])
ys = list(range(len(rows)))
axc.barh(ys, vals, height=0.62, color=cols, edgecolor=[ "#888888", SUST, SUST], linewidth=0.8)
labels = ["", "22% more", "18% more"]
for y, v, lab in zip(ys, vals, labels):
    axc.text(v + 0.03, y, lab, ha="left", va="center", fontsize=FS, color=INK)
# y runs from 2.5 (bottom) to -0.95 (top); the bars end at -0.5, a fraction 3.0/3.45 up.
axc.axvline(1.0, color=INK, lw=0.9, ls=(0, (3, 2)), zorder=3, ymin=0.0, ymax=3.0 / 3.45)
axc.text(1.0, -0.62, "Ideal", ha="center", va="bottom", fontsize=FS, color=INK)
axc.set_yticks(ys)
axc.set_yticklabels(rows, fontsize=FS)
axc.set_ylim(len(ys) - 0.5, -0.95)
axc.set_xlim(0, 1.3)
axc.set_xticks([0, 1])
axc.set_xticklabels(["0", "1"], fontsize=FS)
axc.tick_params(axis="y", length=0, pad=3)
axc.tick_params(axis="x", length=2.5, pad=2)
for s in ("right", "top", "left"):
    axc.spines[s].set_visible(False)
axc.set_xlabel("Extra GPU energy per token when\ntraining on eight GPUs", fontsize=FS, labelpad=2)
title(0.64, "Sustainability", SUST, "What energy does\nthe extra speed cost?", "c")

fig.savefig(OUT)
print("wrote", OUT)
