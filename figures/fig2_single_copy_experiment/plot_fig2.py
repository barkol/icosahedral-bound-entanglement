#!/usr/bin/env python3
"""Figure 2 (single-copy experiment on ibm_aachen), drawing layer: reads only data/fig2.json, writes fig2.gle (GLE, LaTeX
labels, 9 pt, Turbo palette) and compiles it to fig2_single_copy_experiment.pdf. Needs GLE (glx.sourceforge.io)."""
import os, json, shutil, subprocess, numpy as np
from matplotlib import cm as mcm
HERE = os.path.dirname(os.path.abspath(__file__))
J = json.load(open(os.path.join(HERE, "data", "fig2.json")))
PT = 0.3528; FS = 9.0 * PT / 10; FS6 = 8.0 * PT / 10
W_MM, H_MM = 170.0, 80.0
INK = (0.10, 0.10, 0.10); GREY = (0.50, 0.50, 0.50)
tb = lambda x: tuple(mcm.turbo(x)[:3])
CW, CL, CL16 = tb(0.12), tb(0.86), tb(0.60)
cmv = lambda v: "%.4f" % (v / 10.0)
L = ["size %s %s" % (cmv(W_MM), cmv(H_MM)), "set texlabels 1", "set font texcmr", "set hei %.4f" % FS,
     "set cap round", "set join round"]
rgb = lambda c: "rgb(%.4f,%.4f,%.4f)" % tuple(c)
mix = lambda c, w: tuple(w + (1 - w) * x for x in c)
def text(x, y, s, just="cc", col=INK, hei=FS):
    L.extend(["set color " + rgb(col), "set hei %.4f" % hei, "set just " + just, "amove %s %s" % (cmv(x), cmv(y)), 'write "%s"' % s, "set hei %.4f" % FS])
def line(pts, col=INK, lw=0.02, ls="1"):
    pts = [p for p in pts]
    if len(pts) < 2: return
    L.extend(["set color " + rgb(col), "set lwidth %.4f" % lw, "set lstyle " + ls, "amove %s %s" % (cmv(pts[0][0]), cmv(pts[0][1]))]
             + ["aline %s %s" % (cmv(x), cmv(y)) for x, y in pts[1:]] + ["set lstyle 1"])
def fillpoly(pts, col):
    L.append("begin path fill " + rgb(col)); L.append("amove %s %s" % (cmv(pts[0][0]), cmv(pts[0][1])))
    L.extend("aline %s %s" % (cmv(x), cmv(y)) for x, y in pts[1:]); L.extend(["closepath", "end path"])
def box(x0, y0, x1, y1, fill=None, col=INK, lw=0.012):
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
        if xlab: text(s.x0 + s.w / 2, s.y0 - 6.2, xlab, "tc")
        if ylab: L.extend(["set color " + rgb(INK), "set just bc", "amove %s %s" % (cmv(s.x0 - ylab_dx), cmv(s.y0 + s.h / 2)),
                           "begin rotate 90", 'write "%s"' % ylab, "end rotate"])
    def tag(s, t, dx=-9.0): text(s.x0 + dx, s.y0 + s.h + 2.2, r"(\textbf{%s})" % t, "bl")

Y0, H = 12.0, 62.0
ps = np.array(J["ps"]); p0 = J["p0"]; ok = J["okno"]
def window(pn):
    fillpoly([pn.P(ok[0], pn.yl[0]), pn.P(ok[1], pn.yl[0]), pn.P(ok[1], pn.yl[1]), pn.P(ok[0], pn.yl[1])], (0.92, 0.92, 0.92))
    line([pn.P(p0, pn.yl[0]), pn.P(p0, pn.yl[1])], INK, 0.010, "2")
def band(pn, y, sd, col, k=5.0):
    up = [pn.P(x, v) for x, v in zip(ps, y + k * sd)]; lo = [pn.P(x, v) for x, v in zip(ps, y - k * sd)]
    fillpoly(up + lo[::-1], mix(col, 0.65))
def errbar(pn, x, y, sd, col, k=5.0):
    a, b = pn.P(x, y - k * sd), pn.P(x, y + k * sd)
    line([a, b], INK, 0.016); line([(a[0] - 0.7, a[1]), (a[0] + 0.7, a[1])], INK, 0.016); line([(b[0] - 0.7, b[1]), (b[0] + 0.7, b[1])], INK, 0.016)
    marker(x and pn.X(x), pn.Y(y), "fcircle", INK, 1.1)

# (a) witness
a = Panel(11.0, Y0, 28.0, H, (0, 0.3), (0.88, 1.17))
window(a); band(a, np.array(J["W"]), np.array(J["sdW"]), CW)
line([a.P(0, 1.0), a.P(0.3, 1.0)], GREY, 0.012)
line([a.P(x, v) for x, v in zip(ps, J["Wid"])], INK, 0.016, "3")
line([a.P(x, v) for x, v in zip(ps, J["W"])], CW, 0.022)
errbar(a, p0, J["p0_point"]["W"], J["p0_sd_two"]["W"], CW)
a.frame([(0, "0"), (0.1, "0.1"), (0.2, "0.2"), (0.3, "0.3")], [(0.9, "0.9"), (1.0, "1"), (1.1, "1.1")],
        r"admixture weight $p$", r"realignment witness $W$", 8.0)
text(a.X(0.005), a.Y(1.0) - 0.6, "separable", "lt", GREY, FS6); text(a.X(0.005), a.Y(1.0) - 3.6, "bound", "lt", GREY, FS6)
a.tag("a", -10.5)

# (b) smallest PT eigenvalue
b = Panel(50.0, Y0, 30.0, H, (0, 0.3), (-1.0, 4.6))
window(b); s = 1e2
band(b, s * np.array(J["lam"]), s * np.array(J["sdL"]), CL)
line([b.P(0, 0), b.P(0.3, 0)], GREY, 0.012)
line([b.P(x, s * v) for x, v in zip(ps, J["Lid"])], INK, 0.016, "3")
line([b.P(x, s * v) for x, v in zip(ps, J["lam16"])], CL16, 0.020, "6")
line([b.P(x, s * v) for x, v in zip(ps, J["lam"])], CL, 0.022)
errbar(b, p0, s * J["p0_point"]["lam"], s * J["p0_sd_two"]["lam"], CL)
b.frame([(0, "0"), (0.1, "0.1"), (0.2, "0.2"), (0.3, "0.3")], [(-1, "$-1$"), (0, "0"), (2, "2"), (4, "4")],
        r"admixture weight $p$", r"$10^2\,\lambda_{\min}(\bar\rho^{\,T_A})$", 6.0)
b.tag("b", -9.0)
# legend for a,b (shared, in b)
lx, ly = b.X(0.006), b.Y(4.35)
for k, (lab, col, ls, lw) in enumerate([("code subspace", CL, "1", 0.022), ("without projection", CL16, "6", 0.020)]):
    yy = ly - 3.0 * k; line([(lx, yy), (lx + 3.5, yy)], col, lw, ls); text(lx + 4.3, yy, lab, "lc", INK, FS6)
yy = ly - 3.0 * 2; line([(lx + 1.75, yy - 0.9), (lx + 1.75, yy + 0.9)], INK, 0.016); marker(lx + 1.75, yy, "fcircle", INK, 1.1)
text(lx + 4.3, yy, r"two-stage $\pm5\sigma$", "lc", INK, FS6)
line([a.P(0.012, 0.925), a.P(0.045, 0.925)], CW, 0.022); text(a.X(0.055), a.Y(0.925), r"shot $\pm5\sigma$", "lc", INK, FS6)
line([a.P(0.012, 0.90), a.P(0.045, 0.90)], INK, 0.016, "3"); text(a.X(0.055), a.Y(0.90), "ideal state", "lc", INK, FS6)

# (c) significance
c = Panel(116.0, Y0, 23.5, H, (-8, 45), (0, 1))
rows = J["z_rows"]; n = len(rows); gap = 0.6
ys = []; yy = H - 2.6; RS = 4.4 * H / 36.0
for i, r in enumerate(rows):
    if i > 0 and r["boot"] != rows[i - 1]["boot"]: yy -= gap * RS * 0.5
    ys.append(Y0 + yy); yy -= RS
fillpoly([(c.X(-8), ys[2] - 2.5), (c.X(45), ys[2] - 2.5), (c.X(45), Y0 + H), (c.X(-8), Y0 + H)], (0.92, 0.92, 0.92))
line([(c.X(5), Y0), (c.X(5), Y0 + H)], INK, 0.012, "3"); line([(c.X(0), Y0), (c.X(0), Y0 + H)], GREY, 0.010)
for r, y in zip(rows, ys):
    for z, col, off in ((r["zW"], CW, 0.85), (r["zL"], CL, -0.85)):
        x0, x1 = c.X(max(min(0, z), -8)), c.X(max(z, 0) if z > 0 else 0)
        if z < 0: x0, x1 = c.X(max(z, -8)), c.X(0)
        box(x0, y + off - 0.75, x1, y + off + 0.75, mix(col, 0.15), INK, 0.008)
    text(c.x0 - 1.0, y, r["label"].replace("two-stage, without tile of q127", r"$-$ tile of qubit 127").replace("two-stage, without 3 worst-readout tiles", r"$-$ 3 worst-readout tiles").replace("x0.8", r"$\times0.8$").replace("x1.5", r"$\times1.5$").replace("q127", "qubit 127"), "rc", INK, FS6)
c.frame([(0, "0"), (5, "5"), (20, "20"), (40, "40")], [], r"significance ($\sigma$)", None)
text(c.X(44), Y0 + H - 1.2, "two-stage", "rt", INK, FS6)
for k, (lab, col) in enumerate([("$W$", CW), (r"$\lambda_{\min}$", CL)]):
    bx = c.X(22) ; by = ys[1] + 0.3 - 2.6 * k
    box(bx, by - 0.7, bx + 2.0, by + 0.7, mix(col, 0.15), INK, 0.008); text(bx + 2.8, by, lab, "lc", INK, FS6)
c.tag("c", -36.0)

# (d) leave-one-tile-out
d = Panel(150.0, Y0, 18.5, H, (-1, 23), (-1.8, 2.7))
line([d.P(-1, 0), d.P(23, 0)], GREY, 0.010)
for t in J["tiles"]:
    marker(d.X(t["tile"]), d.Y(1e3 * t["dW"]), "fcircle", CW, 1.25)
    marker(d.X(t["tile"]), d.Y(1e3 * t["dlam"]), "fsquare", CL, 1.1)
t22 = [t for t in J["tiles"] if t["tile"] == J["t127"]][0]; t13 = min(J["tiles"], key=lambda t: t["Fmin"])
line([(d.X(t22["tile"]), d.Y(1e3 * max(t22["dW"], t22["dlam"])) + 1.0), (d.X(t22["tile"]), d.Y(1.45))], GREY, 0.008); text(d.X(t22["tile"]) + 0.6, d.Y(1.5), "q127", "br", INK, FS6)
text(d.x0 + d.w - 0.5, d.Y(1e3 * t13["dW"]) + 1.4, r"$F_{\min}=%.2f$" % t13["Fmin"], "br", INK, FS6)
d.frame([(0, "0"), (10, "10"), (20, "20")], [(-1, "$-1$"), (0, "0"), (1, "1"), (2, "2")], "tile left out", r"$10^3\times$ change", 6.0)
marker(d.X(0.8), d.Y(-1.5), "fcircle", CW, 1.25); text(d.X(2.0), d.Y(-1.5), "$W$", "lc", INK, FS6)
marker(d.X(9.5), d.Y(-1.5), "fsquare", CL, 1.1); text(d.X(10.7), d.Y(-1.5), r"$\lambda_{\min}$", "lc", INK, FS6)
d.tag("d", -8.0)

open(os.path.join(HERE, "fig2.gle"), "w").write("\n".join(L) + "\n")
gle = shutil.which("gle") or os.path.expanduser("~/bin/gle")
r = subprocess.run([gle, "-d", "pdf", "-cairo", "fig2.gle"], cwd=HERE, capture_output=True, text=True)
print(r.stdout[-800:], r.stderr[-800:])
os.replace(os.path.join(HERE, "fig2.pdf"), os.path.join(HERE, "fig2_single_copy_experiment.pdf"))
print("-> fig2_single_copy_experiment.pdf")
