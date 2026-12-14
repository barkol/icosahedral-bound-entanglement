import sys as _s, os as _o
_p = _o.path.dirname(_o.path.abspath(__file__))
while not _o.path.exists(_o.path.join(_p, 'fig9.py')): _p = _o.path.dirname(_p)
_s.path.insert(0, _p)
import fig9 as F9
# -*- coding: utf-8 -*-
"""Fig. S6 (SI): boundary vs DPS-2 vs explicit separable state for D and R_g (replaces tab. S13). Data -> data/figS_tests.npz + CSV."""
import os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figS_common import *
NPZ = os.path.join(DATA, "figS_tests.npz")
def licz(tex):
    R = table_rows(tex, "tab:si_quant_tests"); R = [r for r in R if r[0] and not r[0].startswith("State")]
    lab = [re.sub(r"\\mathrm\{ico\}", "ico", r[0]).replace("$", "").replace("\\rho_{ico}", "rho_ico") for r in R]
    M = np.array([[num(c) for c in r[1:8]] for r in R])
    np.savez(NPZ, lab=lab, F=M[:, 0], D=M[:, 1:4], Rg=M[:, 4:7], raw=[r[0] for r in R])
    import csv
    with open(os.path.join(HERE, "..", "..", "data", "figure_tables", "figS_tests_table.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["state", "F", "D_bound", "D_DPS2", "D_explicit", "Rg_bound", "Rg_DPS2", "Rg_explicit"])
        for i in range(len(lab)): w.writerow([lab[i], M[i, 0], *M[i, 1:]])
def rysuj(out):
    import matplotlib.pyplot as plt
    style(); z = np.load(NPZ, allow_pickle=True); n = len(z["lab"]); x = np.arange(n)
    fig = plt.figure(figsize=(F9.TW, 2.150), layout="constrained"); ax = fig.subplots(1, 2, sharey=False)
    for a, k, nm in ((ax[0], "D", r"trace distance $D$"), (ax[1], "Rg", r"generalized robustness $R_g$")):
        v = z[k]; a.plot(x, v[:, 2], "s", mfc="white", mec=fs.INK, ms=5.5, mew=0.8, label="explicit separable state (upper)", zorder=2)
        a.plot(x, v[:, 1], "D", color=WONG["sky"], ms=4, label="DPS-2 (lower)", zorder=3); a.plot(x, v[:, 0], "o", color=WONG["verm"], ms=3, label="bound of theorem", zorder=4)
        a.set_xticks(x); a.set_xticklabels([l.replace("rho_ico", r"$\rho_{\mathrm{ico}}$").replace("p = ", r"$p=").replace("0.14", "0.14$").replace("0.175","0.175$").replace("0.02","0.02$") for l in z["lab"]], rotation=40, ha="right", fontsize=F9.FS); a.set_ylabel(nm); a.grid(axis="x", color=fs.FAINT, lw=0.4)
    ax[0].legend(loc="upper right", fontsize=F9.FL, bbox_to_anchor=(1.0, 0.92))
    paneltags.tag(ax[0], "(a)"); paneltags.tag(ax[1], "(b)"); paneltags.place(fig); fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=170); plt.close(fig)
if __name__ == "__main__":
    if not os.path.exists(NPZ): sys.exit(f"missing cached data {NPZ}")
    rysuj(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "figS_tests"))
