"""Stage 4b: DPS for margin noise + positive/negative DPS code check."""
import sys, json, types, numpy as np
src = open("pyramid.py").read().split("# ------------------------------------------------------------------ etap 0")[0]
ns = {"__file__": __file__ if "__file__" in dir() else "pyramid.py", "__name__": "lib"}
ns["__file__"] = "pyramid.py"
exec(compile(src, "pyramid.py", "exec"), ns)
blk = open("pyramid.py").read()
b4 = blk[blk.index("def sym_isometry"):blk.index('if "e4" not in ck')]
exec(compile(b4, "pyramid.py", "exec"), ns)
sgen, RHO, marg, dps = ns["sgen"], ns["RHO"], ns["marg"], ns["dps_t_min"]
out = {}
rng = np.random.default_rng(7)
s = sgen.random_separable(3, 3, rng=rng)
out["kontrola_sep_t_min"] = dps(s, np.eye(9) / 9, 2)
h = sgen.horodecki_3x3(0.5)
out["kontrola_Horodecki05_t_min_k2"] = dps(h, np.eye(9) / 9, 2)
for nz in ("Tiles", "Pyramid"):
    rA, rB = marg(RHO[nz])
    for k in (2, 3):
        out[f"{nz}_MN_k{k}"] = dps(RHO[nz], np.kron(rA, rB), k)
        print(nz, k, out[f"{nz}_MN_k{k}"], flush=True)
print(json.dumps(out, indent=1))
json.dump(out, open("dps_mn.json", "w"), indent=1)
