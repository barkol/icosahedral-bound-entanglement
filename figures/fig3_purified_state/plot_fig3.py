#!/usr/bin/env python3
"""Figure "Purified state on ibm_kingston", drawing layer: reads only data/fig3.npz (written by
code/purification_experiment/analyze.py) and data/fig3_twirl.npz (written by code/twirl_experiment/analyze_twirl.py), writes fig3.gle (GLE, LaTeX labels, 9 pt, Turbo palette, the style of
the figure of the single-copy experiment) and compiles it to fig3_purified_state.pdf. Needs GLE (glx.sourceforge.io) and pdflatex."""
import os, shutil, subprocess, numpy as np
from matplotlib import cm as mcm
HERE = os.path.dirname(os.path.abspath(__file__))
D = np.load(os.path.join(HERE, "data", "fig3.npz")); TW = np.load(os.path.join(HERE, "data", "fig3_twirl.npz"))
PT = 0.3528; FS = 9.0 * PT / 10; FS6 = 8.0 * PT / 10
W_MM, H_MM = 170.0, 80.0
INK = (0.10, 0.10, 0.10); GREY = (0.50, 0.50, 0.50); SHADE = (0.92, 0.92, 0.92)
tb = lambda x: tuple(mcm.turbo(x)[:3])
CW, CL = tb(0.12), tb(0.86)                                   # blue: omega and the state twirled in the analysis; red: the prepared state
CG = (0.0, 0.62, 0.45)                                        # green: the state twirled by gates on the processor
cmv = lambda v: "%.4f" % (v / 10.0)
L = ["size %s %s" % (cmv(W_MM), cmv(H_MM)), "set texlabels 1", "set font texcmr", "set hei %.4f" % FS, "set cap round", "set join round"]
rgb = lambda c: "rgb(%.4f,%.4f,%.4f)" % tuple(c)
mix = lambda c, w: tuple(w + (1 - w) * x for x in c)
def text(x, y, s, just="cc", col=INK, hei=FS):
    L.extend(["set color " + rgb(col), "set hei %.4f" % hei, "set just " + just, "amove %s %s" % (cmv(x), cmv(y)), 'write "%s"' % s, "set hei %.4f" % FS])
def line(pts, col=INK, lw=0.02, ls="1"):
    L.extend(["set color " + rgb(col), "set lwidth %.4f" % lw, "set lstyle " + ls, "amove %s %s" % (cmv(pts[0][0]), cmv(pts[0][1]))]
             + ["aline %s %s" % (cmv(x), cmv(y)) for x, y in pts[1:]] + ["set lstyle 1"])
def fillpoly(pts, col):
    L.append("begin path fill " + rgb(col)); L.append("amove %s %s" % (cmv(pts[0][0]), cmv(pts[0][1])))
    L.extend("aline %s %s" % (cmv(x), cmv(y)) for x, y in pts[1:]); L.extend(["closepath", "end path"])
def box(x0, y0, x1, y1, fill=None, col=INK, lw=0.008):
    if fill: fillpoly([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], fill)
    line([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)], col, lw)
def marker(x, y, kind="fcircle", col=INK, size=1.3):
    L.extend(["set color " + rgb(col), "amove %s %s" % (cmv(x), cmv(y)), "marker %s %.3f" % (kind, size / 10 / FS)])

class Panel:
    def __init__(s, x0, y0, w, h, xl, yl): s.x0, s.y0, s.w, s.h, s.xl, s.yl = x0, y0, w, h, xl, yl
    def X(s, v): return s.x0 + (v - s.xl[0]) / (s.xl[1] - s.xl[0]) * s.w
    def Y(s, v): return s.y0 + (v - s.yl[0]) / (s.yl[1] - s.yl[0]) * s.h
    def P(s, x, y): return (s.X(x), s.Y(np.clip(y, *s.yl)))
    def frame(s, xt, yt, xlab, ylab, ylab_dx=7.5):
        line([(s.x0, s.y0), (s.x0 + s.w, s.y0), (s.x0 + s.w, s.y0 + s.h), (s.x0, s.y0 + s.h), (s.x0, s.y0)], INK, 0.014)
        for v, t in xt:
            line([(s.X(v), s.y0), (s.X(v), s.y0 + 0.9)], INK, 0.012); text(s.X(v), s.y0 - 1.2, t, "tc")
        for v, t in yt:
            line([(s.x0, s.Y(v)), (s.x0 + 0.9, s.Y(v))], INK, 0.012); text(s.x0 - 1.0, s.Y(v), t, "rc")
        text(s.x0 + s.w / 2, s.y0 - 6.2, xlab, "tc")
        L.extend(["set color " + rgb(INK), "set just bc", "amove %s %s" % (cmv(s.x0 - ylab_dx), cmv(s.y0 + s.h / 2)), "begin rotate 90", 'write "%s"' % ylab, "end rotate"])
    def tag(s, t, dx=-9.0): text(s.x0 + dx, s.y0 + s.h + 2.2, r"(\textbf{%s})" % t, "bl")
    def errbar(s, x, y, sx, sy, col=INK, lw=0.016, cap=0.7):
        if sy:
            a, b = s.P(x, y - sy), s.P(x, y + sy); line([a, b], col, lw)
            if cap: line([(a[0] - cap, a[1]), (a[0] + cap, a[1])], col, lw); line([(b[0] - cap, b[1]), (b[0] + cap, b[1])], col, lw)
        if sx:
            a, b = s.P(x - sx, y), s.P(x + sx, y); line([a, b], col, lw)
            if cap: line([(a[0], a[1] - cap), (a[0], a[1] + cap)], col, lw); line([(b[0], b[1] - cap), (b[0], b[1] + cap)], col, lw)

Y0, H = 12.0, 62.0
# (a) first stage: omega versus the idle delay
a = Panel(11.0, Y0, 36.0, H, (-1, 16), (0, 0.30))
fillpoly([a.P(-1, 1 / 9), a.P(16, 1 / 9), a.P(16, 0.30), a.P(-1, 0.30)], SHADE); line([a.P(-1, 1 / 9), a.P(16, 1 / 9)], GREY, 0.012)
line([a.P(x, y) for x, y in zip(D["delay"], D["om1"])], CW, 0.022)
for x, y, s in zip(D["delay"], D["om1"], D["sd1"]): a.errbar(x, y, 0, s, INK); marker(a.X(x), a.Y(y), "fcircle", CW, 1.3)
a.frame([(0, "0"), (5, "5"), (10, "10"), (15, "15")], [(0, "0"), (0.1, "0.1"), (0.2, "0.2"), (0.3, "0.3")], r"idle delay $\tau$ ($\mu$s)", r"weight $\omega$", 7.0)
text(a.X(-0.5), a.Y(0.285), r"no entanglement detected", "lc", GREY, FS6)
a.tag("a", -9.5)

# (b) second stage: smallest eigenvalue of the partial transpose versus omega
b = Panel(64.0, Y0, 42.0, H, (0, 0.13), (-1.0, 3.9)); s = 1e2
fillpoly([b.P(1 / 9, -1), b.P(0.13, -1), b.P(0.13, 3.9), b.P(1 / 9, 3.9)], SHADE); line([b.P(0, 0), b.P(0.13, 0)], GREY, 0.012)
line([b.P(0, 0), b.P(0.13, s * 0.13 / 5)], INK, 0.016, "3")
sd = D["tile_sd"]
for x, y, e in zip(D["om_t"], D["lam_t"], sd): b.errbar(x, s * y, e[0], s * e[1], CL, 0.010, 0)
for x, y, e in zip(D["om_t"], D["lam_tw_t"], sd): b.errbar(x, s * y, 0, s * e[2], CW, 0.010, 0)
for x, y in zip(D["om_t"], D["lam_t"]): marker(b.X(x), b.Y(s * y), "wsquare", CL, 1.3)
for x, y in zip(D["om_t"], D["lam_tw_t"]): marker(b.X(x), b.Y(s * y), "fcircle", CW, 1.1)
for x, y, e in zip(TW["om_t"], TW["lam_t"], TW["tile_sd"]): b.errbar(x, s * y, e[0], s * e[1], CG, 0.010, 0)
for x, y in zip(TW["om_t"], TW["lam_t"]): marker(b.X(x), b.Y(s * y), "wdiamond", CG, 1.5)
so = float(D["b_om"].std(ddof=1))
for y, e, kind, col in ((D["lam"], D["b_lam"], "fsquare", CL), (D["lam_tw"], D["b_lam_tw"], "fcircle", CW)):
    b.errbar(float(D["omega"]), s * float(y), so, s * float(e.std(ddof=1)), INK)
    marker(b.X(float(D["omega"])), b.Y(s * float(y)), kind, INK, 2.3); marker(b.X(float(D["omega"])), b.Y(s * float(y)), kind, col, 1.8)
b.errbar(float(TW["omega"]), s * float(TW["lam"]), float(TW["b_om"].std(ddof=1)), s * float(TW["b_lam"].std(ddof=1)), INK)
marker(b.X(float(TW["omega"])), b.Y(s * float(TW["lam"])), "fdiamond", INK, 2.8); marker(b.X(float(TW["omega"])), b.Y(s * float(TW["lam"])), "fdiamond", CG, 2.2)
b.frame([(0, "0"), (0.05, "0.05"), (0.10, "0.1")], [(-1, "$-1$"), (0, "0"), (1, "1"), (2, "2"), (3, "3")], r"weight $\omega$", r"$10^2\,\lambda_{\min}(\rho_c^{\,T_A})$", 6.0)
lx, ly = b.X(0.004), b.Y(3.62)
line([(lx + 2.0, ly - 0.9), (lx + 2.0, ly + 0.9)], INK, 0.016); marker(lx + 2.0, ly, "fcircle", INK, 1.1); text(lx + 5.0, ly, r"all tiles, $\pm1\sigma$", "lc", INK, FS6)
yy = ly - 3.0; line([(lx, yy), (lx + 4.0, yy)], INK, 0.016, "3"); text(lx + 5.0, yy, r"family $\rho(\omega)$", "lc", INK, FS6)
for k, (lab, kind, col) in enumerate([("tiles: prepared", "wsquare", CL), ("tiles: twirled in analysis", "fcircle", CW), ("tiles: twirled by gates", "wdiamond", CG)]):
    marker(lx + 2.0, ly - 3.0 * (k + 2), kind, col, 1.2); text(lx + 5.0, ly - 3.0 * (k + 2), lab, "lc", INK, FS6)
b.tag("b", -9.0)

# (c) bootstrap distributions of the smallest eigenvalue
c = Panel(124.0, Y0, 42.0, H, (-4, 14), (0, 30)); edges = np.linspace(-4, 14, 37)
for v, col, w in ((D["b_lam"], CL, 0.45), (D["b_lam_tw"], CW, 0.15)):
    h = 100 * np.histogram(1e3 * v, bins=edges)[0] / len(v)
    for e0, e1, hh in zip(edges[:-1], edges[1:], h):
        if hh > 0: box(c.X(e0), c.Y(0), c.X(e1), c.Y(hh), mix(col, w), INK, 0.006)
h = 100 * np.histogram(1e3 * TW["b_lam"], bins=edges)[0] / len(TW["b_lam"]); pts = [c.P(edges[0], 0)]
for e0, e1, hh in zip(edges[:-1], edges[1:], h): pts += [c.P(e0, hh), c.P(e1, hh)]
line(pts + [c.P(edges[-1], 0)], CG, 0.026)
line([c.P(0, 0), c.P(0, 30)], INK, 0.012, "2")
c.frame([(0, "0"), (5, "5"), (10, "10")], [(0, "0"), (10, "10"), (20, "20"), (30, "30")], r"$10^3\,\lambda_{\min}$", r"bootstrap replicas (\%)", 6.0)
text(c.X(3.4), c.Y(21.0), "prepared", "cb", INK, FS6); text(c.X(9.4), c.Y(28.0), "twirled", "cb", INK, FS6); text(c.X(9.4), c.Y(28.0) - 3.0, "(analysis)", "cb", INK, FS6)
text(c.X(5.6), c.Y(18.6), "twirled", "cb", CG, FS6); text(c.X(5.6), c.Y(18.6) - 3.0, "(gates)", "cb", CG, FS6)
c.tag("c", -9.0)

open(os.path.join(HERE, "fig3.gle"), "w").write("\n".join(L) + "\n")
gle = shutil.which("gle") or os.path.expanduser("~/bin/gle")
r = subprocess.run([gle, "-d", "pdf", "-cairo", "fig3.gle"], cwd=HERE, capture_output=True, text=True)
print(r.stdout[-600:], r.stderr[-600:])
os.replace(os.path.join(HERE, "fig3.pdf"), os.path.join(HERE, "fig3_purified_state.pdf"))
