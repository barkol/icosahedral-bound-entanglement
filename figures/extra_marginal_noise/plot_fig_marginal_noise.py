"""Figure 4 (extra_marginal_noise.pdf): CCNR detection windows in the marginal-noise families as a fraction of the
certified threshold t_cert. Data: compute-if-missing -> data/plot_fig_marginal_noise.npz (from code/classifier_numbers/numbers.json
block L3, code/supporting_checks/V3/opt_filtr.json and window.json, code/supporting_checks/V4/b5_fnf.json)."""
import sys as _s, os as _o
_p = _o.path.dirname(_o.path.abspath(__file__))
while not _o.path.exists(_o.path.join(_p, 'fig9.py')): _p = _o.path.dirname(_p)
_s.path.insert(0, _p)
import fig9 as F9
import os, json, numpy as np
TU = os.path.dirname(os.path.abspath(__file__)); WY = os.path.abspath(os.path.join(TU, "..", "..", "code"))
NPZ = os.path.join(TU, "data", "plot_fig_marginal_noise.npz"); os.makedirs(os.path.dirname(NPZ), exist_ok=True)
if not os.path.exists(NPZ):
    L3 = json.load(open(f"{WY}/classifier_numbers/numbers.json"))["L3"]; A = f"{WY}/supporting_checks"
    OF = json.load(open(f"{A}/V3/opt_filter.json")); OK = json.load(open(f"{A}/V3/window.json"))
    B5 = json.load(open(f"{WY}/supporting_checks/V4/b5_fnf.json"))
    names = ["Horo_0.3", "Horo_0.5", "Horo_0.7", "Tiles", "Pyramid"]
    cert = np.array([L3[k]["t_dps"] for k in names]); ccnr = np.array([L3[k]["t_ccnr"] for k in names])
    fnf = np.array([B5[k[5:]]["t_fnf"] if k.startswith("Horo") else OF[k]["fnf"] for k in names])
    opt = np.array([OF[k]["t_opt_lo"] for k in names])
    ch = [v for k, v in OK.items() if k.startswith("Chess")]
    c_c = np.array([max(v["ccnr"], 0) / v["dps"] for v in ch]); c_f = np.array([v["fccnr"] / v["dps"] for v in ch])
    np.savez(NPZ, names=names, cert=cert, ccnr=ccnr, fnf=fnf, opt=opt, c_c=c_c, c_f=c_f)
d = np.load(NPZ)
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys; sys.path.insert(0, TU)
import paneltags
BLUE, SKY, GREEN, ORANGE, INK, GREY = F9.BLUE, F9.SKY, F9.GREEN, F9.ORANGE, "#1a1a1a", F9.GREY
plt.rcParams.update({"text.usetex": True, "text.latex.preamble": r"\usepackage{amsmath}", "font.family": "serif",
    "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8, "legend.frameon": False,
    "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "xtick.direction": "in", "ytick.direction": "in",
    "hatch.linewidth": 0.6, "savefig.dpi": 300})
fig, (a, b) = plt.subplots(1, 2, figsize=(F9.TW, 2.050), layout="constrained", gridspec_kw={"width_ratios": [1.55, 1]})
lab = [r"Horodecki, $a=0.3$", r"Horodecki, $a=0.5$", r"Horodecki, $a=0.7$", "Tiles", "Pyramid"]
y = np.arange(5)[::-1].astype(float); h = 0.62; cert = d["cert"]
x0 = 0.0
for key, col, nm in [("ccnr", BLUE, "CCNR"), ("fnf", SKY, "CCNR, filter normal form"), ("opt", GREEN, "CCNR, optimized filter")]:
    a.barh(y, d[key] / cert, h, color=col, edgecolor="none", label=nm, zorder=3 - ["ccnr", "fnf", "opt"].index(key) * 0 + (2 - ["ccnr", "fnf", "opt"].index(key)))
a.barh(y, 1 - d["opt"] / cert, h, left=d["opt"] / cert, color="white", edgecolor=ORANGE, hatch="//////", lw=0.6, label=r"undetected by CCNR", zorder=1)
for yy, t in zip(y, cert): a.text(1.02, yy, rf"${t:.3f}$", va="center", ha="left", fontsize=F9.FS)
a.text(1.02, y[0] + 0.7, r"$t_{\mathrm{cert}}$", ha="left", va="bottom", fontsize=F9.FS)
a.set_yticks(y); a.set_yticklabels(lab); a.set_xlim(0, 1.1); a.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); a.set_ylim(-0.5, 4.5); a.tick_params(axis="y", length=0)
a.set_xlabel(r"fraction of the certified limit, $t/t_{\mathrm{cert}}$")
_h, _l = a.get_legend_handles_labels(); fig.legend(_h, _l, loc="outside upper center", ncol=4, handlelength=1.2, columnspacing=1.0, handletextpad=0.5, borderaxespad=0.1)
o = np.argsort(d["c_f"]); k = np.arange(len(o))
b.scatter(d["c_c"][o], k, s=14, facecolors="white", edgecolors=BLUE, lw=0.8, label="CCNR", zorder=3)
b.scatter(d["c_f"][o], k, s=14, color=SKY, edgecolors=INK, lw=0.3, label="FNF", zorder=4)
b.set_xlim(0, 1); b.set_ylim(-1.5, len(o) + 0.5); b.set_yticks([]); b.spines["left"].set_visible(False)
b.set_xlabel(r"$t/t_{\mathrm{cert}}$"); b.set_ylabel(r"42 families", labelpad=8)
b.legend(loc="center", bbox_to_anchor=(0.60, 0.42), ncol=1, handletextpad=0.2, borderaxespad=0.2)
b.axvline(0.88, color=GREY, lw=0.6, ls=":"); b.text(0.86, 1, r"$0.88$", ha="right", va="bottom", fontsize=F9.FS, color=GREY)
F9.tag_rows(fig, [[(a, "(a)"), (b, "(b)")]])
fig.savefig(os.path.join(TU, "extra_marginal_noise.pdf")); fig.savefig(os.path.join(TU, "fig_marginal_noise.png"), dpi=130)
print("ok", d["c_f"].min(), d["c_c"].max(), (d["c_c"] > 0).sum())
