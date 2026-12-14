"""Common figure style: fonts 6-8 pt (labels and legends 8, ticks and annotations 7, sub- and superscripts 6.1) at
scale 1:1 (figure width = text width = 170 mm), colours from the matplotlib turbo palette, one colour per quantity
throughout the article. Import before any plt.rcParams.update: it wraps update so that sizes and preamble are kept."""
import matplotlib as mpl
mpl.use("Agg")
import numpy as np
from matplotlib import cm
FS = 7.0                       # pt: ticki i adnotacje
FL = 8.0                       # pt: axis labels, legends, panel tags (bold)
FSCRIPT = 6.1                  # pt: indices and exponents (none below 6 pt)
TW = 170 / 25.4                # whole: \textwidth of the paper (block 170 mm); figures must exactly match that width => 1:1 scale
def T(x): return mpl.colors.to_hex(cm.turbo(x))
# Mapping Wong -> Turbo (same color = same size throughout the work; points 0.12/0.3/0.5/0.7/0.88 + 0.40)
BLUE, SKY, GREEN, YELLOW, ORANGE, PINK = T(.12), T(.30), "#2da055", T(.70), T(.88), T(.40)
INK, GREY, FAINT = "#1a1a1a", "#6b6b6b", "#d8d8d8"
TURBO = cm.turbo
PRE_EXTRA = (r"\DeclareMathSizes{8}{8}{6.1}{6.1}\DeclareMathSizes{8.0}{8}{6.1}{6.1}\DeclareMathSizes{7}{7}{6.1}{6.1}\DeclareMathSizes{7.0}{7}{6.1}{6.1}")
OVR = {"font.size": FS, "axes.labelsize": FL, "axes.titlesize": FL, "xtick.labelsize": FS, "ytick.labelsize": FS,
       "legend.fontsize": FL, "legend.title_fontsize": FL, "figure.titlesize": FL, "axes.linewidth": 0.7, "lines.linewidth": 1.3,
       "xtick.major.size": 3.2, "ytick.major.size": 3.2, "xtick.minor.size": 1.8, "ytick.minor.size": 1.8,
       "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.major.pad": 2.5, "ytick.major.pad": 2.5,
       "legend.handlelength": 1.5, "legend.labelspacing": 0.3, "savefig.dpi": 600, "text.usetex": True}
_orig = mpl.rcParams.update
def _upd(*a, **k):
    _orig(*a, **k); rc = mpl.rcParams
    pre = rc["text.latex.preamble"]
    if "amsmath" not in pre: pre += r"\usepackage{amsmath}\usepackage{amssymb}"
    if "DeclareMathSizes" not in pre: pre += PRE_EXTRA
    rc["text.latex.preamble"] = pre
    for k_, v in OVR.items(): rc[k_] = v
mpl.rcParams.update = _upd
_upd({"font.family": "serif"})
def min_fontsize(fig):
    """smallest visible non-empty text size (pt) in the figure (Text artists, including tick labels and legends)"""
    import matplotlib.text as mt
    fig.canvas.draw(); m = 1e9; who = None
    for t in fig.findobj(mt.Text):
        if t.get_visible() and t.get_text().strip():
            if t.get_fontsize() < m: m, who = t.get_fontsize(), t.get_text()[:30]
    return m, who

def tag_rows(fig, rows, fs=FL, pad_pt=3.0, h_pad_in=0.10, w_pad_in=0.03):
    """Panel markers (a),(b),... bold: one height in EACH row of panels (above the tallest element of the panel including the legend),
    left edge of the marker = left edge of the full panel outline. rows = [[(ax,"(a)"),(ax,"(b)")], [(ax,"(c)")], ...]. Call this immediately before savefig."""
    eng = fig.get_layout_engine(); Hin = fig.get_size_inches()[1]
    if eng is not None: eng.set(rect=(0, 0, 1, 1 - (pad_pt + fs * 1.35) / 72.0 / Hin), h_pad=h_pad_in, w_pad=w_pad_in, wspace=0.02, hspace=0.03)
    fig.canvas.draw(); r = fig.canvas.get_renderer(); W, H = fig.get_size_inches() * fig.dpi
    for row in rows:
        bbs = [ax.get_tightbbox(r) for ax, _ in row]; yt = max(b.y1 for b in bbs) / H + pad_pt / 72.0 / Hin
        for (ax, lab), b in zip(row, bbs): fig.text(b.x0 / W, yt, r"\textbf{" + lab + "}", ha="left", va="bottom", fontsize=fs)
