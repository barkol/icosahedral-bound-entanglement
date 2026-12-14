"""Figure 7 (extra_gap_bounds.pdf): significance of the two-copy estimate under the variants of the analysis (a) and
bias of the calibration chain in the device noise model (b). Compute-if-missing -> data/fig_F_confidence.npz from
code/two_copy_numbers/two_copy_numbers.json and null_control_numbers.json; the drawing layer only loads it."""
import sys as _s, os as _o
_p = _o.path.dirname(_o.path.abspath(__file__))
while not _o.path.exists(_o.path.join(_p, 'fig9.py')): _p = _o.path.dirname(_p)
_s.path.insert(0, _p)
import fig9 as F9
import os, json, numpy as np
TU = os.path.dirname(os.path.abspath(__file__)); NPZ = os.path.join(TU, "data", "fig_F_confidence.npz")
OB = os.path.join(TU, "..", "..", "code", "two_copy_numbers")
if not os.path.exists(NPZ):
    P = json.load(open(os.path.join(OB, "two_copy_numbers.json")))
    Z = json.load(open(os.path.join(OB, "null_control_numbers.json")))
    z = [P["z"], P["z_jk"], P["z1"], P["z2"], P["z_2st"], Z["Delta"]["z"], Z["Delta"]["z_dwustopniowe"]]
    os.makedirs(os.path.dirname(NPZ), exist_ok=True)
    np.savez(NPZ, z=np.array(z), F=P["F"], sd=P["sd"], b_rho0=0.027, b_ico=0.007, b_lo=0.016, b_hi=0.042)
d = np.load(NPZ)
import sys; sys.path.insert(0, TU)
import figstyle as S; S.apply()
import matplotlib; matplotlib.rcParams.update({"text.usetex": True, "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}", "font.family": "serif", "font.serif": ["Computer Modern Roman"], "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "savefig.dpi": 300})   # jednolity font z rys. 1 (integrator 29.10)
import matplotlib.pyplot as plt
import paneltags as pt
fig, ax = plt.subplots(1, 2, figsize=(F9.TW, 1.900), layout="constrained", gridspec_kw=dict(width_ratios=[1.45, 1]))
a = ax[0]; z = d["z"]
lab = [r"shot bootstrap", r"jackknife, tiles", r"$\delta = 1\%$ transfer", r"$\delta = 2\%$ transfer", r"two-stage bootstrap", r"vs.\ null, shot", r"vs.\ null, two-stage"]
col = [S.BLUE] * 5 + [S.ORANGE] * 2; y = np.arange(len(z))[::-1]
a.barh(y, z, color=col, height=0.62)
for yy, zz in zip(y, z): a.text(zz + 0.08, yy, rf"${zz:.2f}$", va="center", fontsize=F9.FS, zorder=5, bbox=dict(fc="white", ec="none", pad=0.6))
a.axvline(5, color=S.INK, ls="--", lw=0.9, zorder=1); a.text(5.05, y[0] + 0.62, r"$5\sigma$", fontsize=F9.FS, va="bottom")
a.set_yticks(y); a.set_yticklabels(lab); a.set_xlim(0, 7.2); a.set_xlabel(r"significance $z$ of $\hat{\mathcal{F}} > 0$"); pt.tag(a, "(a)")
b = ax[1]
b.bar([0], [d["b_rho0"]], color=S.ORANGE, width=0.6); b.bar([1], [d["b_ico"]], color=S.BLUE, width=0.6)
b.bar([2], [d["b_hi"] - d["b_lo"]], bottom=[d["b_lo"]], color=S.GREY, width=0.6)
b.axhline(float(d["sd"]), color=S.INK, ls=":", lw=1.0); b.text(2.45, float(d["sd"]) + 0.001, r"$\sigma$", fontsize=F9.FS, ha="right", va="bottom")
b.set_xticks([0, 1, 2]); b.set_xticklabels([r"$\rho_0$", r"$\rho_{\mathrm{ico}}$", r"other" + "\n" + r"nulls"]); b.set_xlim(-0.5, 2.5)
b.set_ylabel(r"bias of $\hat{\mathcal{F}}$ (device model)"); pt.tag(b, "(b)")
pt.place(fig, fontsize=F9.FS)
fig.savefig(os.path.join(TU, "extra_gap_bounds.pdf")); fig.savefig(os.path.join(TU, "fig_F_confidence.png"), dpi=200)
