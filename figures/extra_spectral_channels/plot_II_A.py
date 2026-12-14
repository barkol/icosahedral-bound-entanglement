"""Figure 2: drawing layer; loads only data/data_II_A.npz (compute-if-missing via data_II_A.py).
(a) detection matrix, (b) ||R||_1 of chessboard states on the 2032-point grid, (c) |delta G_3| in the Horodecki family and for sigma_star."""
import sys as _s, os as _o
_p = _o.path.dirname(_o.path.abspath(__file__))
while not _o.path.exists(_o.path.join(_p, 'fig9.py')): _p = _o.path.dirname(_p)
_s.path.insert(0, _p)
import fig9 as F9
import os, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import paneltags as pt
from data_II_A import dane
TU = os.path.dirname(os.path.abspath(__file__)); d = dane()
INK, GREY, FAINT = "#1a1a1a", F9.GREY, "#d8d8d8"; BLUE, ORANGE, GREEN, PINK, SKY = F9.BLUE, F9.ORANGE, F9.GREEN, F9.PINK, F9.SKY
plt.rcParams.update({"text.usetex": True, "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}",
    "font.family": "serif", "font.serif": ["Computer Modern Roman"], "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "legend.frameon": False, "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in",
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK, "savefig.dpi": 600, "savefig.pad_inches": 0.02})
ETYK = {"Horo": "Horodecki", "Mixed": "Horodecki + noise", "MN_Horo": "MN Horodecki", "Chess": "Chessboard", "MN_Chess": "MN chessboard",
        "Tiles": "Tiles", "MN_Tiles": "MN Tiles", "Pyramid": "Pyramid", "MN_Pyramid": "MN Pyramid"}
KOL = list(d["kolumny"]); rod = list(d["rodziny"])
NAGL = {"ccnr": "CCNR\n" r"$\|R(\rho)\|_1>1$", "fnf": "CCNR after\nfiltering (FNF)", "dG3": "antisymmetric\nsector " r"$\delta G_3\neq 0$",
        "F": "product-vector\ngap " r"$\mathcal{F}>0$", "klas": "classifier\n(zero FP)"}
P = 100 * d["heat_k"] / d["heat_n"]; N = d["heat_n"][:, 0]
cmap = F9.TURBO
lum = lambda c: 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]

fig = plt.figure(figsize=(F9.TW, 2.900), layout="constrained")
gs = fig.add_gridspec(2, 2, height_ratios=[1.95, 1.05], hspace=0.12, wspace=0.04)
ax = fig.add_subplot(gs[0, :])
xs = np.arange(len(KOL), dtype=float); xs[-1] += 0.18
ys = np.array([i + 0.12 * g for i, g in enumerate([0, 0, 0, 1, 1, 2, 2, 3, 3])])
for i in range(len(rod)):
    for j in range(len(KOL)):
        v = P[i, j]
        ax.add_patch(plt.Rectangle((xs[j] - 0.48, ys[i] - 0.46), 0.96, 0.92, color=cmap(v / 100), lw=0))
        ax.add_patch(plt.Rectangle((xs[j] - 0.48, ys[i] - 0.46), 0.96, 0.92, fill=False, ec=FAINT, lw=0.4))
        ax.text(xs[j], ys[i], f"{v:.0f}" if v in (0, 100) else f"{v:.1f}", ha="center", va="center", fontsize=F9.FS,
                color="white" if lum(cmap(v / 100)[:3]) < 0.45 else INK)
ax.set_xlim(-2.15, xs[-1] + 0.5); ax.set_ylim(ys[-1] + 0.5, ys[0] - 0.5); ax.set_frame_on(False); ax.set_xticks([]); ax.set_yticks([])
for j, c in enumerate(KOL): ax.text(xs[j], ys[0] - 0.55, NAGL[c], ha="center", va="bottom", fontsize=F9.FS, linespacing=1.1)
for i, f in enumerate(rod):
    ax.text(-0.9, ys[i], ETYK[f], ha="right", va="center", fontsize=F9.FS); ax.text(-0.52, ys[i], f"{N[i]}", ha="right", va="center", fontsize=F9.FS)
ax.text(-0.52, ys[0] - 0.55, r"$n$", ha="right", va="bottom", fontsize=F9.FS)
ax.text(-0.064, 0.5, "x", color="none", transform=ax.transAxes, ha="left")   # invisible outline marker: left edge (a) = left edge of panel axis label (b)
pt.tag(ax, "(a)")

g = d["grid2032_R1"]; lo, hi = 100 * (g < 1 - 1e-12).mean(), 100 * (g > 1 + 1e-12).mean()
axb = fig.add_subplot(gs[1, 0])
bins = np.linspace(g.min(), g.max(), 40)
axb.hist(g[g <= 1], bins=bins, color=BLUE, lw=0); axb.hist(g[g > 1], bins=bins, color=ORANGE, lw=0)
axb.axvline(1, ymax=0.62, color=INK, lw=0.6, ls=(0, (3, 2)))
axb.set_ylim(0, 1.6 * np.histogram(g, bins=bins)[0].max()); axb.set_xlabel(r"$\|R\|_1$ of chessboard states"); axb.set_ylabel("states")
axb.text(0.03, 0.97, rf"${lo:.0f}\%$ below 1", transform=axb.transAxes, color=BLUE, va="top", fontsize=F9.FS)
axb.text(0.97, 0.97, rf"${hi:.1f}\%$ above" + "\n" + rf"(max ${g.max():.3f}$)", transform=axb.transAxes, color=ORANGE, va="top", ha="right", fontsize=F9.FS, linespacing=1.1)

axc = fig.add_subplot(gs[1, 1])
a, h = d["horo_a"], d["horo_dG3"]
axc.semilogy(a, h, color=GREEN, lw=1.3, label="Horodecki")
axc.axhline(float(d["sigma_dG3"]), color=F9.PINK, lw=1.6, ls=(0, (5, 2)), label=r"$\sigma_\star$ (not real-product)")
axc.set_ylim(3e-5, 1.2); axc.set_xlim(0, 1)
axc.text(0.98, 0.04, "chessboard, real-product\n" r"separable: $\delta G_3=0$", transform=axc.transAxes, ha="right", va="bottom", fontsize=F9.FS, linespacing=1.1)
axc.axhline(1.5e-4*1.0, color=GREY, lw=0)
axc.set_xlabel(r"Horodecki parameter $a$"); axc.set_ylabel(r"$|\delta G_3|$")
axc.legend(loc="center right", bbox_to_anchor=(1.0, 0.62), handlelength=1.3)
pt.place(fig)
# second row: same rule as paneltags.place (one height per row, left edge of full outline), counted for row (b),(c)
r = fig.canvas.get_renderer(); W, H = fig.get_size_inches() * fig.dpi
bb = [a_.get_tightbbox(r) for a_ in (axb, axc)]; yt = max(b.y1 for b in bb) / H + 3.0 / 72.0 / fig.get_size_inches()[1]
for b, lab in zip(bb, ("(b)", "(c)")): fig.text(b.x0 / W, yt, r"\textbf{" + lab + "}", ha="left", va="bottom", fontsize=F9.FL)
out = os.path.join(TU, "extra_spectral_channels"); fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=220)
print("zapisano", out)
