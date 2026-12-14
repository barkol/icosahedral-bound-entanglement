"""Number of tuples (orbits under copy symmetries preserving both matchings) for Sigma_2m; check stability
value in orbit; number of distinct values. Own basis (4 vectors) and 2nd order ensemble (10 vectors). -> data/classes.json"""
import itertools, json, sys
import numpy as np
sys.path.insert(0, ".")
from short import pairings, tuple_value
from states import pyramid, tiles


def copy_symmetries(m):
    k = 2 * m; pA, pB = pairings(m)
    G = []
    for g in itertools.permutations(range(k)):
        ok = all(g[pA[c]] == pA[g[c]] for c in range(k)) and all(g[pB[c]] == pB[g[c]] for c in range(k))
        if ok:
            G.append(g)
    return G


def classes(n, m, vecs=None):
    k = 2 * m; G = copy_symmetries(m); pA, pB = pairings(m)
    seen, orbits = set(), []
    for t in itertools.product(range(n), repeat=k):
        if t in seen:
            continue
        orb = {tuple(t[g.index(c)] for c in range(k)) for g in G}
        seen |= orb; orbits.append(sorted(orb))
    if vecs is not None and n ** k <= 5000:
        for orb in orbits:
            vals = [tuple_value([vecs[:, i] for i in tt], 3, 3, pA, pB).real for tt in orb]
            assert np.ptp(vals) < 1e-12, "variable value in orbit"
    return len(G), len(orbits)


if __name__ == "__main__":
    out = {}
    for nm, f in (("pyramid", pyramid), ("tiles", tiles)):
        r = f()[0]; lam, E = np.linalg.eigh(r); E = E[:, lam > 1e-9]
        for m in (1, 2, 3):
            g, c = classes(4, m, E)
            out[f"{nm}_baza4_S{2*m}"] = dict(group=g, tuples=4 ** (2 * m), classes=c)
        print(nm, {k: v for k, v in out.items() if k.startswith(nm)})
    for m in (1, 2):
        g, c = classes(10, m)
        out[f"zespol10_S{2*m}"] = dict(group=g, tuples=10 ** (2 * m), classes=c)
    out["zespol10_S6"] = dict(group=6, tuples=10 ** 6, classes_approx=10 ** 6 // 6)
    json.dump(out, open("data/classes.json", "w"), indent=1); print(out)
