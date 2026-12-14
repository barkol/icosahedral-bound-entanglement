"""Figure 3: product-vector gap of chessboard states and conditioning of the range-overlap (Vandermonde) system.
Data layer: data/fig_gap.npz (compute-if-missing from code/supporting_checks). The drawing layer only loads it."""
import sys as _s, os as _o
_p = _o.path.dirname(_o.path.abspath(__file__))
while not _o.path.exists(_o.path.join(_p, 'fig9.py')): _p = _o.path.dirname(_p)
_s.path.insert(0, _p)
import fig9 as F9
import os, sys, json, itertools, numpy as np
KAT = os.path.dirname(os.path.abspath(__file__)); NPZ = os.path.join(KAT, "data", "fig_gap.npz")
AUD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "code", "supporting_checks")

def licz():
    sys.path.insert(0, f"{AUD}/V1"); from v1_lib import chessboard
    CK = json.load(open(f"{AUD}/V2/v2b_ckpt.json"))
    FS = np.array([v[0] for k, v in CK.items() if k.startswith("S")])
    FXmin = min(FS.min(), CK["X(2, 4, 1, 1, 3, 3)"][0])      # as in check.py (min F grid)
    FN = np.array([CK["N%d" % i][0] for i in range(500)])
    ks = []
    for p in itertools.product([1,2,3,4],[1,2,3],[1,2,3,4],[1,2,3],[1,2,3],[1,2,3]):
        if p[4]*p[5] == p[0]*p[1]: continue
        lam = np.linalg.eigvalsh(chessboard(*p))[::-1]; lam = lam[lam > 1e-10]
        V = np.array([[l**k for l in lam] for k in range(1, len(lam)+1)]); ks.append(np.linalg.cond(V))
    os.makedirs(os.path.dirname(NPZ), exist_ok=True)
    np.savez(NPZ, FXmin=FXmin, FS=FS, FN=FN, kappa=np.array(ks), F_tiles=0.028, F_pyramid=0.038)

def rysuj():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    sys.path.insert(0, KAT); import paneltags
    INK, BL, VE, OR, SK = "#1a1a1a", F9.BLUE, F9.GREEN, F9.ORANGE, F9.SKY
    plt.rcParams.update({"text.usetex": True, "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}",
        "font.family": "serif", "font.serif": ["Computer Modern Roman"], "font.size": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7, "legend.frameon": False,
        "axes.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False, "xtick.direction": "in",
        "ytick.direction": "in", "savefig.dpi": 400})
    d = np.load(NPZ); FS, FN, ks = d["FS"], d["FN"], d["kappa"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(F9.TW, 1.800), layout="constrained")
    bins = np.linspace(-13, 0, 27)
    a.hist(np.log10(FS), bins, color=BL, alpha=.85, label=r"integer grid ($%d$ states)" % len(FS))
    a.hist(np.log10(FN), bins, histtype="step", color=OR, lw=1.3, label=r"near the boundary ($%d$)" % len(FN))
    a.set_ylim(0, 700)
    for x in (d["F_tiles"], d["F_pyramid"]):
        a.plot([np.log10(x)], [0], "v", color=VE, mec=INK, mew=0.6, ms=7, clip_on=False, zorder=5)
    a.text(-0.85, 115, "Tiles,\nPyramid", ha="center", va="bottom", color=INK, fontsize=F9.FS)
    a.set_xlim(-13.5, 0); a.set_xlabel(r"$\log_{10}\mathcal{F}$ (chessboard states)"); a.set_ylabel("number of states")
    a.legend(loc="upper left")
    a.text(-12.9, 480, r"$\mathcal{F}=0$ for separable and" "\n" r"Horodecki states (not shown)", ha="left", va="top", fontsize=F9.FS, color=INK)
    nd = ks[ks < 1e12]; nde = int((ks >= 1e12).sum())
    bb = np.linspace(3, 6.5, 15)
    b.hist(np.log10(nd), bb, color=SK, alpha=.9); b.set_ylim(0, 230); b.set_xlim(3, 6.5); b.set_xticks([3, 4, 5, 6])
    b.set_xlabel(r"$\log_{10}\kappa(V)$"); b.set_ylabel("number of states")
    b.text(0.98, 0.98, r"$%d$ with distinct eigenvalues," % len(nd) + "\n" r"$\kappa\in[%.1f\times10^{3},\,%.1f\times10^{6}]$" % (nd.min()/1e3, nd.max()/1e6)
           + "\n" r"$%d$ degenerate ($%.0f\%%$): reduced system" % (nde, 100*nde/len(ks)), transform=b.transAxes, ha="right", va="top", fontsize=F9.FS)
    paneltags.tag(a, "(a)"); paneltags.tag(b, "(b)"); paneltags.place(fig)
    fig.savefig(os.path.join(KAT, "extra_gap_numerics.pdf"))

if __name__ == "__main__":
    if not os.path.exists(NPZ): licz()
    rysuj()
