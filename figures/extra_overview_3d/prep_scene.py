"""Scene of figure 1 (no drawing): from data/compute_graphic3d.npz -> data/scene.json (meshes, colours, markers).
Compute-if-missing. Colours: matplotlib turbo, range 0.05..0.95."""
import os, json, sys, numpy as np
TU = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(TU, "data"); OUT = os.path.join(D, "scene.json")
if os.path.exists(OUT) and "--force" not in sys.argv: print("cache istnieje"); sys.exit()
import matplotlib; matplotlib.use("Agg"); from matplotlib import cm
turbo = cm.get_cmap("turbo")
def tcol(x): return [float(c) for c in turbo(0.18 + 0.74 * float(np.clip(x, 0, 1)))[:3]]
z = np.load(os.path.join(D, "compute_graphic3d.npz")); a, p = z["a"], z["p"]
TMAX = 0.07
mn = np.load(os.path.join(TU, "..", "czesc_II_C", "figures", "data", "plot_fig_marginal_noise.npz"), allow_pickle=True)
names = [str(s) for s in mn["names"]]; opt = dict(zip(names, mn["opt"])); cert0 = dict(zip(names, mn["cert"]))
mk = [{"a": float(x), "p": 0.0, "t": float(opt[f"Horo_{x}"])} for x in (0.3, 0.5, 0.7)]
S = {"a": a.tolist(), "p": p.tolist(), "TMAX": TMAX,
     "t_ccnr": z["t_ccnr"].tolist(), "t_fnf": z["t_fnf"].tolist(), "t_cert": z["t_cert"].tolist(),
     "col_t": [tcol(x / TMAX) for x in np.linspace(0, TMAX, 64)],
     "opt_markers": mk, "opt_marker_col": tcol(0.62 / 1.0), "turbo_cat": {"ccnr": tcol(0.12), "fnf": tcol(0.30), "opt": tcol(0.62), "cert": tcol(0.90)},
     "ico": {"p": z["ico_p"].tolist(), "margin": np.maximum(z["ico_ccnr"] - 1, 0).tolist(), "p_sep": 0.2, "p_meas": 0.14, "win": [0.06, 0.16]}}
json.dump(S, open(OUT, "w")); print("zapisano", OUT, "opt:", mk)
