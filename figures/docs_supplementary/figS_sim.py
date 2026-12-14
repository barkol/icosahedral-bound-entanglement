import sys as _s, os as _o
_p = _o.path.dirname(_o.path.abspath(__file__))
while not _o.path.exists(_o.path.join(_p, 'fig9.py')): _p = _o.path.dirname(_p)
_s.path.insert(0, _p)
import fig9 as F9
# -*- coding: utf-8 -*-
"""Figure S4 (SI): simulations before sending vs experiment (replaces tables S6 and S8). Data -> data/figS_sim.npz."""
import os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figS_common import *
NPZ = os.path.join(DATA, "figS_sim.npz")
def licz(tex):
    A = table_rows(tex, "tab:F_sim"); N = table_rows(tex, "tab:F0_sim")
    A = [r for r in A if not r[0].startswith("experiment")]; N = [r for r in N if not r[0].startswith("experiment")]
    def ms(c): v = nums(c); return v[0], v[1]
    np.savez(NPZ, lab_a=np.array([r[0] for r in A]), asym_a=[num(r[1]) for r in A], mean_a=[ms(r[2])[0] for r in A], sd_a=[ms(r[2])[1] for r in A],
             P5_a=[num(r[5]) for r in A], P5d_a=[num(r[6]) for r in A],
             lab_n=np.array([r[0] for r in N]), asym_n=[num(r[1]) for r in N], mean_n=[ms(r[2])[0] for r in N], sd_n=[ms(r[2])[1] for r in N], Ppass_n=[num(r[6]) for r in N],
             exp_a=(0.1288, 0.0214), exp_n=(0.0102, 0.0288), ideal_a=1 / 9, ideal_n=0.0)
def rysuj(out):
    import matplotlib.pyplot as plt
    style(); d = np.load(NPZ, allow_pickle=True)
    fig = plt.figure(figsize=(F9.TW, 2.150), layout="constrained"); ax = fig.subplots(1, 2, sharey=False, gridspec_kw={"width_ratios": [5, 7]})
    for a, s, ideal, exp, lab in ((ax[0], "a", d["ideal_a"], d["exp_a"], r"$\hat{\mathcal{F}}$"), (ax[1], "n", d["ideal_n"], d["exp_n"], r"$\hat{\mathcal{F}}_0$")):
        L = d["lab_" + s]; n = len(L); y = np.arange(n)[::-1]
        a.axvspan(exp[0] - exp[1], exp[0] + exp[1], color=WONG["sky"], alpha=0.35, lw=0); a.axvline(exp[0], color=WONG["blue"], lw=1.0)
        a.axvline(float(ideal), color=fs.INK, ls="--", lw=0.8)
        a.errorbar(d["mean_" + s], y, xerr=d["sd_" + s], fmt="o", color=WONG["verm"], ms=3.6, capsize=2, lw=1.0, zorder=3)
        a.plot(d["asym_" + s], y, "D", mfc="white", mec=fs.INK, ms=3.4, mew=0.8, zorder=4)
        for yi, k in zip(y, range(n)):
            t = (r"$P=%.2f\ (%.2f)$" % (d["P5_a"][k], d["P5d_a"][k])) if s == "a" else (r"$P=%.2f$" % d["Ppass_n"][k])
            a.annotate(t, (1.0, yi), xycoords=("axes fraction", "data"), xytext=(4, 0), textcoords="offset points", ha="left", va="center", fontsize=F9.FS, color=fs.GREY, annotation_clip=False)
        a.set_yticks(y); a.set_yticklabels(list(L), fontsize=F9.FS); a.set_ylim(-0.7, n - 0.3); a.set_xlabel(lab); a.grid(axis="y", color=fs.FAINT, lw=0.4)
        a.spines["left"].set_visible(False); a.tick_params(axis="y", length=0)
    ax[0].set_xlim(0.04, 0.17); ax[1].set_xlim(-0.04, 0.09); ax[0].set_xticks([0.05, 0.10, 0.15]); ax[1].set_xticks([0.0, 0.04, 0.08])
    paneltags.tag(ax[0], "(a)"); paneltags.tag(ax[1], "(b)"); paneltags.place(fig)
    fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=170); plt.close(fig)
if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "figS_sim")
    if not os.path.exists(NPZ): sys.exit(f"missing cached data {NPZ}")
    rysuj(out)
