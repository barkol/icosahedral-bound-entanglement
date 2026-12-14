"""Classification figure of docs/additional_results.pdf (fig_be_classification.pdf). Loads only the
group-split outputs of code/classifier_numbers/group_split/ (fig1g_data.npz, fig1g_statistics.json, fig1g_quality.json;
computed by group_split.py) and code/classifier_numbers/numbers.json (CCNR) and audit_numbers.json (F > 0)."""
import sys as _s, os as _o
_p = _o.path.dirname(_o.path.abspath(__file__))
while not _o.path.exists(_o.path.join(_p, 'fig9.py')): _p = _o.path.dirname(_p)
_s.path.insert(0, _p)
import fig9 as F9
import os, json, numpy as np
import matplotlib; matplotlib.use("Agg")
matplotlib.rcParams.update({"text.usetex": True, "font.family": "serif", "font.size": 12, "axes.labelsize": 12,
                            "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 9,
                            "axes.linewidth": 0.8, "savefig.dpi": 300})
import matplotlib.pyplot as plt, matplotlib.patches as mpatches, matplotlib.colors as mcol
from matplotlib import gridspec
from sklearn.metrics import roc_curve
TU = os.path.dirname(os.path.abspath(__file__))
OB = os.path.join(TU, "..", "..", "code", "classifier_numbers"); GR = os.path.join(OB, "group_split")
d = np.load(os.path.join(GR, "fig1g_data.npz"), allow_pickle=True)
st = json.load(open(os.path.join(GR, "fig1g_statistics.json")))
L2 = json.load(open(os.path.join(OB, "numbers.json")))["L2"]
LUKA = json.load(open(os.path.join(OB, "audit_numbers.json")))["luka"]   # F > 0 (V2-R1)
ORANGE, BLUE, GREEN, PINK, YELLOW, SKY, VERM, BLACK = F9.YELLOW, F9.BLUE, F9.GREEN, F9.PINK, "#F0E442", F9.SKY, F9.ORANGE, "#000000"
y, s_rf, s_lr, fam = d["y_tr"], d["s_rf"], d["s_lr"], d["fam_tr"]

fig = plt.figure(figsize=(F9.TW, 4.300))
gs = gridspec.GridSpec(2, 2, hspace=0.50, wspace=0.55, left=0.11, right=0.97, top=0.90, bottom=0.10)
ax = {k: fig.add_subplot(gs[i, j]) for k, (i, j) in zip("abcd", [(0, 0), (0, 1), (1, 0), (1, 1)])}


def lab(a, t):
    pass


# a: wspolczynniki Lasso
coef, names = d["coef"], d["names"]
NAZ = {"S1": r"\Sigma_1", "S2": r"\Sigma_2", "G1": "G_1", "G2": "G_2", "D1": "D_1", "D2": "D_2", "C3": "C_3", "C4": "C_4"}
def ladnie(n):
    cz = n.split(" ")
    out = []
    for c in cz:
        b, _, e = c.partition("^")
        out.append(NAZ[b] + (f"^{e}" if e else ""))
    return "$" + r"\,".join(out) + "$"
idx = np.argsort(np.abs(coef))[::-1][:10][::-1]
a = ax["a"]
for k, c in enumerate(coef[idx]):
    a.barh(k, c, color=VERM if c > 0 else BLUE, hatch=None if c > 0 else "////", edgecolor="black", lw=0.4)
for k, c in enumerate(coef[idx]):
    a.text(c + (0.05 if c > 0 else -0.05) * np.abs(coef).max(), k, "+" if c > 0 else r"$-$", va="center",
           ha="left" if c > 0 else "right", fontsize=F9.FS)
a.set_yticks(range(10)); a.set_yticklabels([ladnie(names[i]) for i in idx], fontsize=F9.FS)
lo, hi = coef[idx].min(), coef[idx].max(); a.set_xlim(1.35 * lo, 1.25 * hi)   # +/- signs inside frame (as in obliczenia/fig1_plot.py, W2)
a.axvline(0, color="black", lw=0.6); a.set_xlabel("Lasso coefficient")
a.legend([mpatches.Patch(facecolor=VERM, edgecolor="black", lw=0.4), mpatches.Patch(facecolor=BLUE, hatch="////", edgecolor="black", lw=0.4)], [r"$\uparrow P(\mathrm{BE})$", r"$\downarrow P(\mathrm{BE})$"],
         fontsize=F9.FS, loc="lower right")
lab(a, "a")

# b: recall by families (protocol A, 5 splits, part omitted)
J = json.load(open(os.path.join(GR, "fig1g_quality.json")))
a = ax["b"]
FAM = [("Horo", "Horodecki"), ("Mixed", "Horodecki + noise"), ("MN_Horo", "MN Horodecki"), ("Chess", "Chessboard"),
       ("MN_Chess", "MN chessboard"), ("Tiles", "Tiles"), ("MN_Tiles", "MN Tiles"), ("Pyramid", "Pyramid"), ("MN_Pyramid", "MN Pyramid")]
yy = np.arange(len(FAM))[::-1]
z0 = [100 * J["rodziny"][f]["zeroFP"] for f, _ in FAM]; z1 = [100 * J["rodziny"][f]["fpr01"] for f, _ in FAM]
a.barh(yy, z1, 0.62, color="white", edgecolor=BLUE, hatch="////", lw=0.8, label=r"FPR $\leq 0.1\%$")
a.barh(yy, z0, 0.62, color=BLUE, label="zero FP")
for y_, v in zip(yy, z0):
    a.text(v - 2 if v > 15 else v + 2, y_, f"{v:.0f}", va="center", ha="right" if v > 15 else "left", fontsize=F9.FS,
           color="white" if v > 15 else "black")
a.set_yticks(yy); a.set_yticklabels([l for _, l in FAM], fontsize=F9.FS); a.set_xlim(0, 100)
a.set_xlabel(r"RF recall on held-out BE (\%)")
a.legend(fontsize=F9.FL, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, columnspacing=0.8, handlelength=1.4, borderaxespad=0.1)
lab(a, "b")

# c: ROC curves, FPR axis on symlog scale (zero FP visible)
a = ax["c"]
for s_cv, s_te, c, nm, kcv, kte, l1, l2 in ((s_rf, d["h_rf"], VERM, "RF", "auc_rf_cv", "auc_rf_test", "-", "--"),
                                             (s_lr, d["h_lr"], BLUE, "LR", "auc_lr_cv", "auc_lr_test", "-.", ":")):
    f1, t1, _ = roc_curve(y, s_cv); f2, t2, _ = roc_curve(d["y_te"], s_te)
    a.plot(f1, t1, l1, color=c, lw=1.8, drawstyle="steps-post", label=f"{nm} CV ({st[kcv]:.3f})")
    a.plot(f2, t2, l2, color=c, lw=1.3, drawstyle="steps-post", label=f"{nm} test ({st[kte]:.3f})")
a.set_xscale("symlog", linthresh=1e-4, linscale=0.6)
a.axvline(1e-3, color="0.5", ls=":", lw=0.8)
a.plot(0, st["rf_zeroFP_tpr_cv"], "*", color=VERM, ms=11, zorder=6, clip_on=False, label=f"RF zero FP ({100*st['rf_zeroFP_tpr_cv']:.0f}\\%)")
a.plot(L2["ccnr_fpr"], L2["ccnr_tpr"], "s", color=GREEN, ms=7, zorder=6, clip_on=False, label=f"CCNR ({100*L2['ccnr_tpr']:.0f}\\%)")
a.plot(0, LUKA["frac"], "v", color="#7f7f7f", ms=7, zorder=6, clip_on=False, label=f"$\\mathcal{{F}}>0$ ({100*LUKA['frac']:.0f}\\%)")
a.set_xlim(0, 1); a.set_ylim(0.0, 1.01)
a.set_xticks([0, 1e-4, 1e-3, 1e-2, 1e-1, 1]); a.set_xticklabels(["0", r"$10^{-4}$", r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$", "1"])
a.set_xlabel("False positive rate"); a.set_ylabel("True positive rate")
a.grid(True, alpha=0.2); a.legend(fontsize=F9.FL, loc="lower right", framealpha=0.9, labelspacing=0.18)
lab(a, "c")

# d: confusion matrix on reserved part at zero-FP threshold
a = ax["d"]
tn, fp, fn, tp = J["cm_test_zeroFP"]
cm = np.array([[tn, fp], [fn, tp]]); pct = cm / cm.sum(axis=1, keepdims=True)
a.imshow(pct, cmap=F9.TURBO, aspect="auto", norm=mcol.Normalize(0, 1.0))
a.set_xticks([0, 1]); a.set_yticks([0, 1]); a.set_xticklabels(["SEP", "BE"]); a.set_yticklabels(["SEP", "BE"])
a.set_xlabel("Predicted"); a.set_ylabel("True")
for i in range(2):
    for j in range(2):
        a.text(j, i, f"{cm[i, j]}\n({100*pct[i, j]:.1f}\\%)", ha="center", va="center", fontsize=F9.FS, fontweight="bold", color="white" if (0.2126 * F9.TURBO(pct[i, j])[0] + 0.7152 * F9.TURBO(pct[i, j])[1] + 0.0722 * F9.TURBO(pct[i, j])[2]) < 0.45 else "black")
a.set_title(f"RF, held-out set, zero-FP threshold\n({tp+fn} BE, {tn+fp} SEP)", fontsize=F9.FL, pad=6)
lab(a, "d")
fig.canvas.draw(); _r = fig.canvas.get_renderer(); _W, _H = fig.get_size_inches() * fig.dpi
for _row in (("a", "b"), ("c", "d")):
    _bb = [ax[k].get_tightbbox(_r) for k in _row]; _yt = max(b_.y1 for b_ in _bb) / _H + 3.0 / 72.0 / fig.get_size_inches()[1]
    for k, b_ in zip(_row, _bb): fig.text(b_.x0 / _W, _yt, r"\textbf{(" + k + ")}", ha="left", va="bottom", fontsize=F9.FL)
fig.savefig(os.path.join(TU, "fig_be_classification.pdf"))
fig.savefig(os.path.join(TU, "_fig_be_classification_preview.png"), dpi=110)
import matplotlib.image as mpimg
im = mpimg.imread(os.path.join(TU, "_fig_be_classification_preview.png"))
plt.imsave(os.path.join(TU, "_fig_be_classification_gray.png"), im[..., :3] @ [0.299, 0.587, 0.114], cmap="gray")
print("ok")
