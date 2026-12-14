"""Gilbert for states at the DPS threshold: does the classifier produce false alarms?"""
import json, sys, numpy as np
from multiprocessing import Pool
src = open("pyramid.py").read()
ns = {"__file__": "pyramid.py", "__name__": "lib"}
exec(compile(src.split("# ------------------------------------------------------------------ etap 0")[0], "p", "exec"), ns)
exec(compile(src[src.index("def gilbert"):src.index('if "e5" not in ck')], "p", "exec"), ns)
RHO, marg, gilbert = ns["RHO"], ns["marg"], ns["gilbert"]
def stan(nz, typ, t):
    r0 = RHO[nz]; rA, rB = marg(r0)
    s = np.eye(9) / 9 if typ == "bialy" else np.kron(rA, rB)
    return (1 - t) * r0 + t * s
zad = [(nz, typ, t) for nz in ("Tiles", "Pyramid") for typ, ts in (("bialy", (0.10, 0.15)), ("MN", (0.15, 0.25, 0.30))) for t in ts]
def run(z):
    h = gilbert(stan(*z), 40000, np.random.default_rng(11))
    return list(z) + [h[-1][1], h[-6][1] if len(h) > 6 else None]
if __name__ == "__main__":
    with Pool(len(zad)) as p:
        wyn = p.map(run, zad)
    for w in wyn: print(w)
    json.dump(wyn, open("gilbert_bound.json", "w"), indent=1)
