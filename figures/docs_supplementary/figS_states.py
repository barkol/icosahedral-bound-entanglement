import sys as _s, os as _o
_p = _o.path.dirname(_o.path.abspath(__file__))
while not _o.path.exists(_o.path.join(_p, 'fig9.py')): _p = _o.path.dirname(_p)
_s.path.insert(0, _p)
import fig9 as F9
# -*- coding: utf-8 -*-
"""Figure of the seed states (documents): (a) dimensionality of the correlation ellipsoid, (b) Caratheodory distance. Data -> data/figS_states.npz."""
import os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figS_common import *
NPZ = os.path.join(DATA, "figS_states.npz")
def clean(s): return re.sub(r"\\textbf\{([^}]*)\}", r"\1", s).replace("$^{a}$", "").strip()
def licz(tex):
    E = table_rows(tex, "tab:ellipsoid_entropy"); C = table_rows(tex, "tab:caratheodory")
    lab_e, H, lo, hi, ch = [], [], [], [], []
    for r in E:
        v = nums(re.sub(r"\\textbf\{([^}]*)\}", r"\1", r[1]).replace("--", " ")); lab_e.append(clean(r[0])); H.append(v[0])
        lo.append(v[1] if len(v) > 2 else np.nan); hi.append(v[2] if len(v) > 2 else np.nan); ch.append(clean(r[2]).replace("\\","").replace("textbf{","").replace("}",""))
    lab_c, d, rank = [], [], []
    for r in C:
        lab_c.append(clean(r[0])); d.append(2e-4 if "<" in r[1] else num(r[1])); rank.append(r[2].replace("$","").strip())
    np.savez(NPZ, lab_e=lab_e, H=H, lo=lo, hi=hi, ch=ch, lab_c=lab_c, d=d, rank=rank)
    import csv
    with open(os.path.join(HERE, "..", "..", "data", "figure_tables", "figS_states_tables.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["table", "state", "value", "range_lo", "range_hi", "channels_or_rank"])
        for i in range(len(lab_e)): w.writerow(["S2_ellipsoid", lab_e[i], H[i], lo[i], hi[i], ch[i]])
        for i in range(len(lab_c)): w.writerow(["S3_caratheodory_dF", lab_c[i], d[i], "", "", rank[i]])
def rysuj(out):
    import matplotlib.pyplot as plt
    style(); z = np.load(NPZ, allow_pickle=True)
    fig = plt.figure(figsize=(F9.TW, 2.250), layout="constrained"); ax = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.15, 1]})
    a = ax[0]; n = len(z["H"]); y = np.arange(n)[::-1]
    for yi, h, lo, hi, c, l in zip(y, z["H"], z["lo"], z["hi"], z["ch"], z["lab_e"]):
        col = WONG["verm"] if "chessboard" in l else (WONG["blue"] if "Separable" in l else WONG["green"])
        if not np.isnan(lo): a.plot([lo, hi], [yi, yi], color=col, lw=2.2, alpha=0.5, solid_capstyle="butt")
        a.plot([h], [yi], "o", color=col, ms=5.5, mec=fs.INK, mew=0.5); a.annotate(r"$%.2f$" % h, (h, yi), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=F9.FS, color=fs.GREY); a.annotate(r"$%s$ ch." % c.replace("/8", r"/8").replace("--", "-"), (2.2, yi), xycoords=("data", "data"), va="center", ha="left", fontsize=F9.FS, color=fs.GREY, annotation_clip=False)
    a.axvline(np.log(8), color=fs.FAINT, lw=0.7); a.set_xlim(0, 2.16); a.set_yticks(y); a.set_yticklabels([l.replace("(7{,}500 states)", "").replace("(2{,}000 states)", "").replace("(500 states)", "") for l in z["lab_e"]], fontsize=F9.FS)
    a.set_xlabel(r"$H_\sigma$ (dotted: $\ln 8$)"); a.grid(axis="y", color=fs.FAINT, lw=0.4); a.spines["left"].set_visible(False); a.tick_params(axis="y", length=0)
    b = ax[1]; m = len(z["d"]); yb = np.arange(m)[::-1]
    for yi, d, l, rk in zip(yb, z["d"], z["lab_c"], z["rank"]):
        sep = l.startswith("Separable"); b.plot([d], [yi], "v" if sep else "o", color=WONG["blue"] if sep else WONG["verm"], ms=6, mec=fs.INK, mew=0.5)
        b.annotate((r"$<2\times10^{-4}$" if sep else r"$%.4f$" % d), (d, yi), xytext=(9, 0), textcoords="offset points", va="center", fontsize=F9.FS, color=fs.GREY)
    b.set_xscale("log"); b.set_xlim(1e-4, 0.4); b.set_xticks([1e-4, 1e-2]); b.set_yticks(yb); b.set_yticklabels([l.replace("($k = 2$--$20$)", "").replace("Chess(", r"Chess$(").replace("(2,3,1,2,1,3)", "(2,3,1,2,1,3)$") if False else l for l in z["lab_c"]], fontsize=F9.FS)
    b.set_xlabel(r"distance $d_F$"); b.grid(axis="y", color=fs.FAINT, lw=0.4); b.spines["left"].set_visible(False); b.tick_params(axis="y", length=0)
    paneltags.tag(a, "(a)"); paneltags.tag(b, "(b)"); paneltags.place(fig); fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=170); plt.close(fig)
if __name__ == "__main__":
    if not os.path.exists(NPZ): sys.exit(f"missing cached data {NPZ}")
    rysuj(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "figS_states"))
