"""Figure 6 (extra_two_copy_gap.pdf): two-copy measurement of the gap on ibm_aachen and the null control.
Loads only data/fig_F_aachen.npz and data/fig_F_zero.npz (computed by code/two_copy_numbers/two_copy_numbers.py and
null_control_numbers.py)."""
import sys as _s, os as _o
_p = _o.path.dirname(_o.path.abspath(__file__))
while not _o.path.exists(_o.path.join(_p, 'fig9.py')): _p = _o.path.dirname(_p)
_s.path.insert(0, _p)
import fig9 as F9
import os, numpy as np, figstyle as F, matplotlib
F.apply()
matplotlib.rcParams.update({"font.size": 12, "axes.labelsize": 12, "xtick.labelsize": 11, "ytick.labelsize": 11,
                            "legend.fontsize": 9.5, "axes.linewidth": 0.8, "savefig.dpi": 300, "lines.linewidth": 1.5})
import matplotlib.pyplot as plt  # noqa: E402
TU = os.path.dirname(os.path.abspath(__file__))
d = np.load(os.path.join(TU, "data", "fig_F_aachen.npz"))
z = np.load(os.path.join(TU, "data", "fig_F_zero.npz"))
fig, ax = plt.subplots(1, 2, figsize=(F9.TW, 2.450), gridspec_kw=dict(width_ratios=[1, 1.15], wspace=0.55, left=0.10, right=0.985, top=0.84, bottom=0.19))
lab = lambda a, t, x=-0.24: a.text(x, 1.03, r"\textbf{" + t + "}", transform=a.transAxes, fontsize=F9.FS, va="bottom", ha="left")

# (a) two-fold calibration: y - g2 r versus v
a = ax[0]; v, y, r, war, f2, g2 = d["v"], d["y"], d["r"], d["war"], float(d["f2"]), float(d["g2"])
yc = y - g2 * r; xx = np.linspace(0, 0.9, 10)
a.plot(xx, f2 * xx, color=F.INK, lw=1.1, label=rf"fit $f_2 v$, $f_2 = {f2:.3f}$")
a.plot(xx, xx, color=F.GREY, lw=0.9, ls="--", label="ideal")
jit = np.where(war == "n", -0.012, 0.012)
a.plot(v[war == "n"] + jit[war == "n"], yc[war == "n"], "o", ms=5.5, color=F.BLUE, mec=F.INK, mew=0.6, ls="none", label="references, direct")
a.plot(v[war == "f"] + jit[war == "f"], yc[war == "f"], "s", ms=5.0, mfc="white", mec=F.ORANGE, mew=1.2, ls="none", label="references, flipped")
ye = float(d["y_ens"]) - g2 * float(d["r_ens"])
a.plot([float(d["m2"])], [ye], "*", ms=11, color=F.GREEN, mec=F.INK, mew=0.6, ls="none", label=r"ensemble $\rho\otimes\rho$")
a.set_xlim(-0.05, 0.92); a.set_ylim(-0.05, 0.92)
a.set_xlabel(r"ideal value $v$"); a.set_ylabel(r"$\bar y - g_2 \bar r$")
a.legend(loc="upper left", handlelength=1.4, borderaxespad=0.2, labelspacing=0.3)
pass

# (b) estymaty F
a = ax[1]
rows = [(r"planned", float(d["F"]), [float(d["sd"]), float(d["sd2"]), float(d["sdj"])]),
        (r"intercept model", float(d["F3"]), None), (r"direct readout only", float(d["Fn"]), None), (r"flipped readout only", float(d["Ff"]), None)]
names = {"aer": "sim.\\ Aer", "aer2x": "sim.\\ Aer, $2\\times$", "koher": "sim.\\ coherent"}
rows += [(names[str(n)], float(f), [float(s)]) for n, f, s in zip(d["mc_names"], d["mc_F"], d["mc_sd"])]
rows += [(r"null control $\rho_0$", float(z["F0"]), [float(z["sd"]), float(z["sd2"]), float(z["sdj"])]),
         (r"sim.\ Aer, $\rho_0$", float(z["mc_F"]), [float(z["mc_sd"])])]
yy = np.arange(len(rows))[::-1].astype(float); yy[4:] -= 0.5; yy[7:] -= 0.5
a.axvline(1 / 9, color=F.INK, ls="--", lw=0.9); a.axvline(0, color=F.GREY, lw=0.8)
for (n, f, e), y0 in zip(rows, yy):
    sim = n.startswith("sim")
    if e is not None and not sim:
        for k, (s, ls, off) in enumerate(zip(e, ["-", (0, (4, 2)), (0, (1, 1.2))], [0.0, 0.22, -0.22])):
            a.plot([f - s, f + s], [y0 + off] * 2, color=[F.BLUE, F.ORANGE, F.GREEN][k], ls=ls, lw=1.6)
    elif e is not None:
        a.plot([f - e[0], f + e[0]], [y0] * 2, color=F.GREY, lw=1.4)
    zero = "rho_0" in n and not sim
    a.plot([f], [y0], "D" if sim else ("s" if zero else "o"), ms=6 if not sim else 5, color="white" if sim else (F.YELLOW if zero else F.BLUE), mec=F.INK, mew=0.8, zorder=5)
a.set_yticks(yy); a.set_yticklabels([n for n, *_ in rows])
a.tick_params(axis="y", length=0)
a.set_xlim(-0.065, 0.19); a.set_xticks([-0.05, 0, 0.05, 0.1, 0.15]); a.set_xlabel(r"$\hat{\mathcal{F}}(a^*,b^*)$")
a.text(1 / 9 + 0.003, yy[0] + 0.55, r"$1/9$", fontsize=F9.FS, va="bottom")
from matplotlib.lines import Line2D
h = [Line2D([], [], color=F.BLUE, lw=1.6), Line2D([], [], color=F.ORANGE, lw=1.6, ls=(0, (4, 2))), Line2D([], [], color=F.GREEN, lw=1.6, ls=(0, (1, 1.2)))]
a.legend(h, ["shots", "two-stage", "tile jackknife"], loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3, handlelength=1.4, columnspacing=0.7, handletextpad=0.4, borderaxespad=0.2)
a.set_ylim(yy[-1] - 0.7, yy[0] + 1.0)
pass
F9.tag_rows(fig, [[(ax[0], "(a)"), (ax[1], "(b)")]])
WY = TU
fig.savefig(os.path.join(WY, "extra_two_copy_gap.pdf"))
fig.savefig(os.path.join(TU, "fig_F_aachen_preview.png"), dpi=170)
from PIL import Image
Image.open(os.path.join(TU, "fig_F_aachen_preview.png")).convert("L").save(os.path.join(TU, "fig_F_aachen_gray.png"))
print("zapisano extra_two_copy_gap.pdf")
