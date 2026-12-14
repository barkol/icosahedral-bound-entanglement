#!/usr/bin/env python3
"""Figure 1 (geometry of the icosahedral state), drawing layer: reads only data/geom_ico.json, projects 3D -> 2D,
writes geom_ico.gle (GLE, 7 pt, Turbo palette) and compiles it to fig1_geometry.pdf. Needs GLE (glx.sourceforge.io)."""
import os, json, shutil, subprocess, numpy as np
from matplotlib import cm as mcm
HERE = os.path.dirname(os.path.abspath(__file__)); J = json.load(open(os.path.join(HERE, "data", "geom_ico.json")))
PT = 0.3528; FS = 7.0 * PT / 10; FS6 = 6.0 * PT / 10
W_MM, H_MM = 170.0, 50.0
INK = (0.10, 0.10, 0.10); GREY = (0.55, 0.55, 0.55)
tb = lambda x: tuple(mcm.turbo(x)[:3]); rgb = lambda c: "rgb(%.4f,%.4f,%.4f)" % tuple(c); mix = lambda c, w: tuple(w + (1 - w) * x for x in c)
cmv = lambda v: "%.4f" % (v / 10.0)
L = ["size %s %s" % (cmv(W_MM), cmv(H_MM)), "begin texpreamble", r"\usepackage{amssymb}", "end texpreamble", "set texlabels 1", "set texscale scale", "set font texcmr", "set hei %.4f" % FS, "set cap round", "set join round"]
def text(x, y, s, just="cc", col=INK, hei=FS):
    L.extend(["set color " + rgb(col), "set hei %.4f" % hei, "set just " + just, "amove %s %s" % (cmv(x), cmv(y)), 'write "%s"' % s, "set hei %.4f" % FS])
def line(pts, col=INK, lw=0.02, ls="1"):
    L.extend(["set color " + rgb(col), "set lwidth %.4f" % lw, "set lstyle " + ls, "amove %s %s" % (cmv(pts[0][0]), cmv(pts[0][1]))]
             + ["aline %s %s" % (cmv(x), cmv(y)) for x, y in pts[1:]] + ["set lstyle 1"])
def fillpoly(pts, col, stroke=None):
    L.append("begin path fill " + rgb(col) + (" stroke" if stroke else "")); L.append("amove %s %s" % (cmv(pts[0][0]), cmv(pts[0][1])))
    L.extend("aline %s %s" % (cmv(x), cmv(y)) for x, y in pts[1:]); L.extend(["closepath", "end path"])
def dot(x, y, col, r=0.55, edge=INK):
    L.extend(["set color " + rgb(col), "amove %s %s" % (cmv(x), cmv(y)), "begin path fill %s" % rgb(col), "circle %s" % cmv(r), "end path",
              "set color " + rgb(edge), "set lwidth 0.008", "circle %s" % cmv(r)])
el, az = np.radians(18), np.radians(-32)
Rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
Rx = np.array([[1, 0, 0], [0, np.cos(el), -np.sin(el)], [0, np.sin(el), np.cos(el)]])
R = Rx @ np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]]) @ Rz      # screen: x to the right, y in gore, z do widza
def proj(p, c, s): q = R @ np.asarray(p); return (c[0] + s * q[0], c[1] + s * q[1], q[2])
V = np.array(J["V"]); sig = J["sig"]; verts = np.array(J["verts"])
COL = [tb(x) for x in (0.08, 0.22, 0.36, 0.64, 0.80, 0.93)]
ylab = H_MM - 3.0
def tag(x, t): text(x, ylab, r"(\textbf{%s})" % t, "bl")

def ico_panel(c, s, labels_for_axis, title):
    P = [proj(v, c, s) for v in verts]
    # front faces light; edges: back dotted, front solid
    front = set()
    for f in J["faces"]:
        n = np.cross(verts[f[1]] - verts[f[0]], verts[f[2]] - verts[f[0]]); n *= np.sign(n @ verts[f].mean(0))
        if (R @ n)[2] > 0: front.update(tuple(sorted(e)) for e in [(f[0], f[1]), (f[1], f[2]), (f[0], f[2])])
    for e in J["edges"]:
        if tuple(e) not in front: line([P[e[0]][:2], P[e[1]][:2]], mix(GREY, 0.35), 0.008, "2")
    axes = sorted(range(6), key=lambda m: 0)
    for m in range(6):          # osie: najpierw odcinek, kolor wg etykiety
        k = labels_for_axis[m]; a, b = proj(V[m], c, s), proj(-V[m], c, s)
        line([b[:2], a[:2]], COL[k], 0.024)
    for e in J["edges"]:
        if tuple(e) in front: line([P[e[0]][:2], P[e[1]][:2]], GREY, 0.011)
    for m in range(6):
        k = labels_for_axis[m]
        for sgn in (1, -1):
            p = proj(sgn * V[m], c, s); dot(p[0], p[1], COL[k], 0.6 if sgn > 0 else 0.45)
        p = proj(1.22 * V[m], c, s); text(p[0], p[1], "$%d$" % (k + 1), "cc", INK, FS6)
    text(c[0], c[1] - 1.22 * s, title, "tc")

s = 13.0
# (a) strona A: os v_k z etykieta k
ico_panel((22.0, 29.0), s, list(range(6)), r"party $A$: axes $v_k$")
tag(2.0, "a")
# (b) strona B: os v_{sigma(k)} z kolorem i etykieta k
inv = {sig[k]: k for k in range(6)}
ico_panel((64.0, 29.0), s, [inv[m] for m in range(6)], r"party $B$: axes $v_{\sigma(k)}$")
tag(44.0, "b")
text(43.0, 4.0, r"product vectors $\psi_k = v_k\otimes v_{\sigma(k)}$: same colour and label in (a) and (b)", "cc", INK, FS6)

# (c) sfera: g(a) = min_b <a,b|P_K|a,b>
c3 = (108.0, 26.5); s3 = 14.0
th, ph, G = np.array(J["th"]), np.array(J["ph"]), np.array(J["G"]); g0, g1 = 1 / 9, 1 / 3
pt = lambda t, p: np.array([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)])
quads = []
for i in range(len(th) - 1):
    for j in range(len(ph) - 1):
        cs = [pt(th[i], ph[j]), pt(th[i + 1], ph[j]), pt(th[i + 1], ph[j + 1]), pt(th[i], ph[j + 1])]
        z = (R @ np.mean(cs, 0))[2]
        if z > -0.02:
            val = np.mean([G[i, j], G[i + 1, j], G[i + 1, j + 1], G[i, j + 1]])
            shade = 0.80 + 0.20 * max(z, 0)
            quads.append((z, [proj(p, c3, s3)[:2] for p in cs], tuple(shade * x for x in tb(0.05 + 0.9 * (val - g0) / (g1 - g0)))))
for z, pts, col in sorted(quads, key=lambda q: q[0]):
    L.extend(["set color " + rgb(col), "set lwidth 0.006"]); fillpoly(pts, col, stroke=True)
L.extend(["set color " + rgb(INK), "set lwidth 0.012", "amove %s %s" % (cmv(c3[0]), cmv(c3[1])), "circle %s" % cmv(s3)])
for m in range(6):
    for sgn in (1, -1):
        p = proj(sgn * V[m], c3, s3)
        if p[2] > 0: dot(p[0], p[1], (1, 1, 1), 0.5)
fc = []
for f in J["faces"]:
    n = verts[f].mean(0); n /= np.linalg.norm(n); p = proj(n, c3, s3)
    if p[2] > 0: L.extend(["set color " + rgb(INK), "set lwidth 0.012", "amove %s %s" % (cmv(p[0]), cmv(p[1])), "circle %s" % cmv(0.45)])
text(c3[0], c3[1] - 1.32 * s3 + 0.6, r"$g(a)=\min_b\langle a,b|P_K|a,b\rangle$", "tc")
# colour bar
bx, by0, by1 = c3[0] + s3 + 4.0, c3[1] - 12.0, c3[1] + 12.0
n = 40
for i in range(n):
    y0, y1 = by0 + (by1 - by0) * i / n, by0 + (by1 - by0) * (i + 1) / n
    fillpoly([(bx, y0), (bx + 1.6, y0), (bx + 1.6, y1), (bx, y1)], tb(0.05 + 0.9 * (i + 0.5) / n))
line([(bx, by0), (bx + 1.6, by0), (bx + 1.6, by1), (bx, by1), (bx, by0)], INK, 0.008)
text(bx + 2.3, by0, r"$\mathcal{F}=1/9$", "lc", INK, FS6); text(bx + 2.3, by1, r"$1/3$", "lc", INK, FS6)
dot(bx + 0.8, by1 + 3.0, (1, 1, 1), 0.5); text(bx + 2.3, by1 + 3.0, r"$\pm v_k$", "lc", INK, FS6)
L.extend(["set color " + rgb(INK), "set lwidth 0.012", "amove %s %s" % (cmv(bx + 0.8), cmv(by0 - 3.0)), "circle %s" % cmv(0.45)])
text(bx + 2.3, by0 - 3.0, "face centres", "lc", INK, FS6)
tag(88.0, "c")

# (d) rodzina rho(omega) na odcinku
x0, x1, yA = 141.0, 167.0, 36.0
X = lambda w: x0 + (x1 - x0) * w
fillpoly([(X(0), yA - 0.9), (X(1 / 9), yA - 0.9), (X(1 / 9), yA + 0.9), (X(0), yA + 0.9)], tb(0.88))
fillpoly([(X(1 / 9), yA - 0.9), (X(1), yA - 0.9), (X(1), yA + 0.9), (X(1 / 9), yA + 0.9)], tb(0.18))
for w, t in ((0, "0"), (1 / 9, ""), (5 / 9, ""), (1, "1")):
    line([(X(w), yA - 1.6), (X(w), yA + 1.6)], INK, 0.012)
text(X(0), yA + 2.4, r"$\rho_{\mathrm{ico}}$", "bc", INK, FS6); text(X(5 / 9), yA + 2.4, r"$\mathbb{I}/9$", "bc", INK, FS6); text(X(1), yA + 2.4, r"$P_5/5$", "bc", INK, FS6)
text(X(0), yA - 2.2, "$0$", "tc", INK, FS6); text(X(5 / 9), yA - 2.2, "$5/9$", "tc", INK, FS6); text(X(1), yA - 2.2, "$1$", "tc", INK, FS6)
text((x0 + x1) / 2, yA + 7.5, r"$\rho(\omega)=(1-\omega)\frac{P_4}{4}+\omega\frac{P_5}{5}$", "bc", INK, FS6)
# enlargement of the region of the threshold
z0, z1, yB = 0.085, 0.120, 17.0
Z = lambda w: x0 + (x1 - x0) * (w - z0) / (z1 - z0)
line([(X(z0), yA - 0.9), (Z(z0), yB + 0.9)], GREY, 0.008, "2"); line([(X(z1), yA - 0.9), (Z(z1), yB + 0.9)], GREY, 0.008, "2")
fillpoly([(Z(z0), yB - 0.9), (Z(1 / 9), yB - 0.9), (Z(1 / 9), yB + 0.9), (Z(z0), yB + 0.9)], tb(0.88))
fillpoly([(Z(1 / 9), yB - 0.9), (Z(z1), yB - 0.9), (Z(z1), yB + 0.9), (Z(1 / 9), yB + 0.9)], tb(0.18))
line([(Z(1 / 9), yB - 1.6), (Z(1 / 9), yB + 1.6)], INK, 0.014)
text(Z(1 / 9), yB - 2.2, "$1/9$", "tc", INK, FS6)
we, sd = J["omega_exp"], J["omega_sd_two"]
line([(Z(we - 5 * sd), yB + 2.6), (Z(we + 5 * sd), yB + 2.6)], INK, 0.014)
for w in (we - 5 * sd, we + 5 * sd): line([(Z(w), yB + 2.0), (Z(w), yB + 3.2)], INK, 0.014)
dot(Z(we), yB + 2.6, (1, 1, 1), 0.5)
text(Z(we), yB + 3.9, r"ibm\_aachen, $\pm5\sigma$", "bc", INK, FS6)
for w in (0.09, 0.10, 0.11, 0.12):
    line([(Z(w), yB - 0.9), (Z(w), yB - 1.4)], INK, 0.008)
text(Z(0.09), yB - 2.2, "$0.09$", "tc", INK, FS6); text(Z(0.10), yB - 2.2, "$0.10$", "tc", INK, FS6)
fillpoly([(x0, 5.0), (x0 + 2.5, 5.0), (x0 + 2.5, 6.6), (x0, 6.6)], tb(0.88)); text(x0 + 3.3, 5.8, "PPT entangled", "lc", INK, FS6)
fillpoly([(x0, 1.8), (x0 + 2.5, 1.8), (x0 + 2.5, 3.4), (x0, 3.4)], tb(0.18)); text(x0 + 3.3, 2.6, "separable", "lc", INK, FS6)
text((x0 + x1) / 2, yB - 5.0, r"weight $\omega=\mathrm{Tr}(P_K\rho)$", "tc", INK, FS6)
tag(134.0, "d")

open(os.path.join(HERE, "geom_ico.gle"), "w").write("\n".join(L) + "\n")
r = subprocess.run([shutil.which("gle") or os.path.expanduser("~/bin/gle"), "-d", "pdf", "-cairo", "geom_ico.gle"], cwd=HERE, capture_output=True, text=True)
print(r.stdout[-600:], r.stderr[-600:])
os.replace(os.path.join(HERE, "geom_ico.pdf"), os.path.join(HERE, "fig1_geometry.pdf"))
print("-> fig1_geometry.pdf")
