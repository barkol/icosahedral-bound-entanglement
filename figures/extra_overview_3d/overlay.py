"""Figure 1: text and legends drawn over the Blender renders in render/ (width 170 mm, fonts 7-8 pt).
Usage: python overlay.py [variant=final] [dpi=600]. Output: extra_overview_3d.pdf/.png/_transparent.png and the font
measurement overlay_measurement.json."""
import os, sys, json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.image as mpimg
TU = os.path.dirname(os.path.abspath(__file__)); V = sys.argv[1] if len(sys.argv) > 1 else "final"; DPI = int(sys.argv[2]) if len(sys.argv) > 2 else 600
F_AX, F_TICK, F_TAG = 8.0, 7.0, 8.0
WIN = 481.89 / 72.0; GAP = 0.04   # drawing width in inches (170 mm), panel spacing
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix", "text.usetex": False,
                     "font.size": F_TICK, "pdf.fonttype": 42, "savefig.dpi": DPI})
INK = "#1a1a1a"
def wczytaj(nazwa):
    img = mpimg.imread(f"{TU}/render/{nazwa}.png"); K = json.load(open(f"{TU}/render/{nazwa}_anchors.json"))
    al = img[..., 3] > 0.03; ys, xs = np.where(al); H, W = al.shape
    # zapas na opisy: lewo, dol, gora, prawo (px render)
    x0, x1 = max(0, xs.min() - K["pad"][0]), min(W, xs.max() + K["pad"][1]); y0, y1 = max(0, ys.min() - K["pad"][2]), min(H, ys.max() + K["pad"][3])
    img = img[y0:y1, x0:x1]
    def shift(o):
        if isinstance(o, dict): return {k: shift(v) for k, v in o.items()}
        if isinstance(o, list) and len(o) == 2 and all(isinstance(t, (int, float)) for t in o): return [o[0] - x0, o[1] - y0]
        if isinstance(o, list): return [shift(t) for t in o]
        return o
    return img, shift(K["pix"]), img.shape[1], img.shape[0]
PADA = (170, 40, 40, 140); PADB = (150, 30, 330, 140)
def laduj(nazwa, pad):
    K = json.load(open(f"{TU}/render/{nazwa}_anchors.json")); K["pad"] = pad; json.dump(K, open(f"{TU}/render/{nazwa}_anchors.json", "w")); return wczytaj(nazwa)
def T(ax, xy, txt, off=(0, 0), ha="center", va="center", fs=F_TICK, arrow=False, **kw):
    ap = dict(arrowstyle="-", lw=0.5, color=INK, shrinkA=1, shrinkB=2) if arrow else None
    return ax.annotate(txt, xy=xy, xytext=off, textcoords="offset points", ha=ha, va=va, fontsize=fs, color=INK, arrowprops=ap, annotation_clip=False, **kw)
def draw(transparent=False):
    from matplotlib.lines import Line2D
    IA, P, wa, ha_ = laduj(f"terrain_{V}", PADA); IB, Q, wb, hb = laduj("rod_final", PADB)
    s = (WIN - GAP) / (wa + wb)   # cale na piksel
    Hin = max(ha_, hb) * s; fig = plt.figure(figsize=(WIN, Hin)); fig.patch.set_alpha(0 if transparent else 1)
    def panel(x_in, img, w, h, lab):
        ax = fig.add_axes([x_in / WIN, (Hin - h * s) / 2 / Hin, w * s / WIN, h * s / Hin]); ax.imshow(img, extent=(0, w, h, 0), interpolation="none")
        ax.set_xlim(0, w); ax.set_ylim(h, 0); ax.axis("off")
        ax.text(0.0, 1.0, lab, transform=ax.transAxes, fontsize=F_TAG, fontweight="bold", ha="left", va="top", color=INK); return ax
    a = panel(0, IA, wa, ha_, "(a)"); b = panel(wa * s + GAP, IB, wb, hb, "(b)")
    C = json.load(open(f"{TU}/data/scene.json"))["turbo_cat"]
    for v, xy in P["x_ticks"].items(): T(a, xy, v, (-3, -9))
    for v, xy in P["y_ticks"].items():
        if v != "0.0": T(a, xy, v, (-11, -1), "right", bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.7))
    for v, xy in P["z_ticks"].items():
        if v != "0.0": T(a, xy, v, (-5, 0), "right")
    T(a, P["x_ticks"]["0.1"], "0", (-11, -1), "right")
    T(a, P["x_name"], "seed a", (0, -24), fs=F_AX)
    T(a, P["y_ticks"]["0.06"], "white noise p", (16, 11), "left", fs=F_AX)
    T(a, P["z_name"], "marginal noise t", (-3, 8), "left", "bottom", fs=F_AX)
    T(a, P["floor"], "all states PPT", (40, 6), "left")
    h = [Line2D([], [], color=C["cert"], lw=2.0), Line2D([], [], color=C["fnf"], lw=2.0, ls=(0, (2.2, 1.4))), Line2D([], [], color=C["ccnr"], lw=2.4, ls=(0, (0.1, 1.9)), dash_capstyle="round"),
         Line2D([], [], marker="o", ls="", color=C["opt"], markersize=5, markeredgecolor=INK, markeredgewidth=0.3)]
    a.legend(h, ["certified (level-2 extension)", "CCNR after filter normal form", "CCNR, no filter", "optimized local filter"], loc="upper right",
             bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=F_AX, handlelength=1.6, labelspacing=0.25, borderaxespad=0.0, handletextpad=0.45)
    for v, xy in Q["x_ticks"].items(): T(b, xy, v, (-3, -9))
    for v, xy in Q["z_ticks"].items():
        if v != "0.0": T(b, xy, v, (-5, 0), "right")
    T(b, Q["x_ticks"]["0.0"], "0", (-9, -1), "right")
    T(b, Q["x_name"], "white noise p", (0, -24), fs=F_AX)
    T(b, Q["z_name"], "margin", (-2, 8), "left", "bottom", fs=F_AX)
    h = [Line2D([], [], color=C["cert"], lw=2.0), Line2D([], [], color="#9e9e9e", lw=4), Line2D([], [], color=C["fnf"], lw=4, alpha=0.55),
         Line2D([], [], marker="o", ls="", color=C["opt"], markersize=5, markeredgecolor=INK, markeredgewidth=0.3)]
    b.legend(h, ["PPT for all p", "separable, p ≥ 0.2", "5σ window, p = 0.06 to 0.16", "p = 0.14 (ibm_aachen)"], loc="upper right", bbox_to_anchor=(1.0, 1.0),
             frameon=False, fontsize=F_AX, handlelength=1.4, labelspacing=0.25, borderaxespad=0.0, handletextpad=0.45)
    return fig, (WIN, Hin)
def pomiar(fig):
    fig.canvas.draw(); out = {}
    for t in fig.findobj(matplotlib.text.Text):
        if t.get_text().strip() and t.get_visible(): out[round(t.get_fontsize(), 2)] = out.get(round(t.get_fontsize(), 2), 0) + 1
    return out
if __name__ == "__main__":
    nm = "extra_overview_3d" if V == "final" else f"fig1_variant_{V}"
    fig, (w, h) = draw(False); m = pomiar(fig); fig.savefig(f"{TU}/{nm}.pdf"); fig.savefig(f"{TU}/{nm}.png", dpi=DPI)
    if V == "final":
        fig2, _ = draw(True); fig2.savefig(f"{TU}/{nm}_transparent.png", dpi=DPI, transparent=True)
        json.dump({"wymiar_in": [round(w, 3), round(h, 3)], "wymiar_mm": [round(w * 25.4, 1), round(h * 25.4, 1)], "rozmiary_fontow_pt_liczba_tekstow": m}, open(f"{TU}/overlay_measurement.json", "w"), indent=1)
    print("zapisano", round(w * 25.4, 1), "x", round(h * 25.4, 1), "mm; fonty:", m)
