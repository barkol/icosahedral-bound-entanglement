import sys as _s, os as _o
_p = _o.path.dirname(_o.path.abspath(__file__))
while not _o.path.exists(_o.path.join(_p, 'fig9.py')): _p = _o.path.dirname(_p)
_s.path.insert(0, _p)
import fig9 as F9
# -*- coding: utf-8 -*-
"""Figure S3 (SI): witness of the gap, significance and quantitative limits vs p (replaces tables S5 and S12). Data -> data/figS_gap.npz."""
import os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figS_common import *
NPZ = os.path.join(DATA, "figS_gap.npz"); FGAP = 0.1111111103
def licz(tex):
    A = table_rows(tex, "tab:gap_witness"); Q = table_rows(tex, "tab:si_quant_hw")
    p = np.array([num(r[0]) for r in A]); om = np.array([num(r[1]) for r in A]); zs = np.array([num(r[2]) for r in A]); z2 = np.array([num(r[3]) for r in A])
    p2 = np.array([num(r[0]) for r in Q]); assert len(p) == len(p2) + 0 or True
    # boundary table has 9 rows (p = 0 ... 0.16), witness table 10 (up to 0.18)
    col = lambda k: np.array([num(r[k]) for r in Q])
    n = len(p2); assert np.allclose(p[:n], p2) and np.allclose(om[:n], col(1), atol=1e-4)
    np.savez(NPZ, p=p, omega=om, z_shots=zs, z_two=z2, F=FGAP, p_b=p2, D_H=col(3), D_2S=col(4), Rg_H=col(5), Rr_H=col(6), unent_H=col(7))
def rysuj(out):
    import matplotlib.pyplot as plt
    style(); d = np.load(NPZ); p = d["p"]; pb = d["p_b"]
    fig = plt.figure(figsize=(F9.TW, 1.950), layout="constrained"); ax = fig.subplots(1, 3)
    a = ax[0]; F = float(d["F"]); a.axhline(F, color=fs.INK, ls="--", lw=0.8); a.text(0.005, F + 0.002, r"$\mathcal{F}=1/9$", fontsize=F9.FS, va="bottom", ha="left")
    a.plot(p, d["omega"], "o-", color=WONG["blue"], ms=3.3, lw=1.0, label=r"$\omega$")
    a.plot(pb, F - d["D_H"], "s-", color=WONG["verm"], ms=3.0, lw=1.0, label=r"$\omega_{\mathrm{H}}=\mathcal{F}-D\,(\mathrm{H})$")
    a.axvline(0.14, color=fs.FAINT, lw=0.7, zorder=0); a.set_xlabel(r"admixture $p$"); a.set_ylabel(r"weight outside the range"); a.legend(loc="lower right")
    a.set_ylim(0.0, 0.14)
    b = ax[1]; b.plot(p, d["z_shots"], "o-", color=WONG["blue"], ms=3.3, lw=1.0, label=r"shot bootstrap"); b.plot(p, d["z_two"], "^-", color=WONG["green"], ms=3.3, lw=1.0, label=r"two-stage bootstrap")
    b.axhline(5, color=fs.INK, ls="--", lw=0.8); b.axhline(0, color=fs.FAINT, lw=0.6); b.axvline(0.14, color=fs.FAINT, lw=0.7, zorder=0)
    b.set_yscale("symlog", linthresh=10, linscale=0.7); b.set_yticks([-10, 0, 5, 10, 100]); b.set_yticklabels(["-10", "0", "5", "10", "100"])
    b.set_xlabel(r"admixture $p$"); b.set_ylabel(r"$z=(\mathcal{F}-\omega)/\sigma_\omega$"); b.legend(loc="lower left", bbox_to_anchor=(0.0, 0.0))
    c = ax[2]
    for k, mk, col, lab in (("D_H", "o", WONG["blue"], r"$D$ (H)"), ("D_2S", "x", WONG["sky"], r"$D$ (2S)"), ("Rg_H", "s", WONG["green"], r"$R_g$ (H)"), ("Rr_H", "^", WONG["orange"], r"$R_r$ (H)"), ("unent_H", "d", WONG["purple"], r"$1-\Lambda$ (H)")):
        v = d[k]; m = v > 0; c.plot(pb[m], v[m], mk + "-", color=col, ms=3.2, lw=0.9, label=lab)
    c.set_yscale("log"); c.axvline(0.14, color=fs.FAINT, lw=0.7, zorder=0); c.set_xlabel(r"admixture $p$"); c.set_ylabel(r"lower bound"); c.set_ylim(top=40.0); c.legend(loc="upper right", ncol=2, columnspacing=0.8, handletextpad=0.4)
    for x, l in zip(ax, ("(a)", "(b)", "(c)")): paneltags.tag(x, l)
    paneltags.place(fig); fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=170); plt.close(fig)
if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "figS_gap")
    if not os.path.exists(NPZ): sys.exit(f"missing cached data {NPZ}")
    rysuj(out)
