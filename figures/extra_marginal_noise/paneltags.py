"""Common panel markers (a), (b), ... for composite figures: one height for all panels (above the highest element
of any panel, including titles and legends), left edge of each marker = left edge of full outline of its panel
(with axis label). Usage: tag(ax, "(a)") during drawing, place(fig) right before savefig."""
_REG = {}
def tag(ax, label):
    _REG.setdefault(id(ax.figure), []).append((ax, label))
def place(fig, pad_pt=3.0, fontsize=8):
    items = _REG.pop(id(fig), [])
    if not items: return
    eng = fig.get_layout_engine(); Hin = fig.get_size_inches()[1]
    if eng is not None: eng.set(rect=(0, 0, 1, 1 - (pad_pt + fontsize * 1.35) / 72.0 / Hin))   # bar for markers above layout
    fig.canvas.draw(); r = fig.canvas.get_renderer(); W, H = fig.get_size_inches() * fig.dpi
    bbs = [ax.get_tightbbox(r) for ax, _ in items]
    ytop = max(b.y1 for b in bbs) / H + pad_pt / 72.0 / fig.get_size_inches()[1]
    for (ax, lab), b in zip(items, bbs):
        fig.text(b.x0 / W, ytop, r"\textbf{" + lab + "}", ha="left", va="bottom", fontsize=fontsize)
