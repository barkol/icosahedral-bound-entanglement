import sys as _s, os as _o
_p = _o.path.dirname(_o.path.abspath(__file__))
while not _o.path.exists(_o.path.join(_p, 'fig9.py')): _p = _o.path.dirname(_p)
_s.path.insert(0, _p)
import fig9 as F9
# -*- coding: utf-8 -*-
"""Fig. S2 (SI): certification robustness (replaces table S4 from the long version). Data -> data/figS_robust.npz (compute-if-missing)."""
import os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figS_common import *
NPZ = os.path.join(DATA, "figS_robust.npz")
def licz(tex):
    R = table_rows(tex, "tab:be_robust"); lab, W, zW, lam, zl, ind = [], [], [], [], [], []
    for r in R:
        l = r[0]; ind.append("dagger" in l); l = re.sub(r"\$\^\\dagger\$|\^\\dagger", "", l).strip()
        lab.append(l); W.append(num(r[1])); zW.append(num(r[2])); lam.append(num(r[3])); zl.append(num(r[4]))
    np.savez(NPZ, lab=np.array(lab), W=W, zW=zW, lam=lam, zl=zl, ind=ind)
def rysuj(out):
    import matplotlib.pyplot as plt
    style(); d = np.load(NPZ, allow_pickle=True); n = len(d["lab"]); y = np.arange(n)[::-1]
    fig = plt.figure(figsize=(F9.TW, 2.700), layout="constrained")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.55, 1], wspace=0.04)
    ax0 = fig.add_subplot(gs[0]); ax1 = fig.add_subplot(gs[1], sharey=ax0)
    for ax, z, v, nm, c in ((ax0, d["zW"], d["W"], "W", WONG["blue"]), (ax1, d["zl"], d["lam"], r"\lambda", WONG["verm"])):
        for yi, zi, vi, ii in zip(y, z, v, d["ind"]):
            ax.plot([zi], [yi], "o", ms=4.2, mfc=("white" if ii else c), mec=c, mew=1.0, zorder=3)
            ax.annotate(r"$%s=%s$" % (nm, ("%.4f" % vi)), (zi, yi), xytext=(5, 0), textcoords="offset points", va="center", ha="left", fontsize=F9.FS, color=fs.GREY, bbox=dict(fc="white", ec="none", pad=0.4, alpha=0.85))
        ax.axvline(5, color=fs.INK, lw=0.8, ls="--", zorder=1); ax.axvline(0, color=fs.FAINT, lw=0.6, zorder=0)
        ax.set_xscale("symlog", linthresh=10, linscale=0.7); ax.set_xlim(-8, 4e2)
        ax.set_xticks([-5, 0, 5, 10, 100]); ax.set_xticklabels(["-5", "0", "5", "10", "100"])
        ax.grid(axis="y", color=fs.FAINT, lw=0.4); ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    ax0.set_yticks(y); ax0.set_yticklabels([l for l in d["lab"]], fontsize=F9.FS); ax1.tick_params(labelleft=False)
    ax0.set_ylim(-0.7, n - 0.3)
    ax0.set_xlabel(r"$z_W=(W-1)/\sigma_W$"); ax1.set_xlabel(r"$z_\lambda=\lambda/\sigma_\lambda$")
    paneltags.tag(ax0, "(a)"); paneltags.tag(ax1, "(b)"); paneltags.place(fig)
    fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=170); plt.close(fig)
if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "figS_robust")
    if not os.path.exists(NPZ): sys.exit(f"missing cached data {NPZ}")
    rysuj(out)
