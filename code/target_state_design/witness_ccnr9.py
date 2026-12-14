"""CCNR witness from dedicated settings (random coverage of Paul operator witness strings: 9 of 81).
Expected value and sigma analytically (polynomially, read-out mitigation), aer/pesym scenarios, p (admixture I/9).
-> data/witness_ccnr9.json"""
import itertools, json, sys
import numpy as np
sys.path.insert(0, ".")
from single_copy_analysis import ccnr_operator, op4, SETTINGS, linear_estimator
from single_copy_stat import probs_all, CODE9
from circuits_be import emb9
from states import pyramid, tiles

US = 293e-6


def cover(M):
    P = [p for p in itertools.product("IXYZ", repeat=4) if abs(np.trace(M @ op4(p))) > 1e-10]
    need, chosen = set(P), []
    while need:
        best = max(SETTINGS, key=lambda s: sum(all(p[q] in ("I", s[q]) for q in range(4)) for p in need))
        need -= {p for p in need if all(p[q] in ("I", best[q]) for q in range(4))}
        chosen.append(best)
    return chosen


def evaluate(name, sec, p, scen):
    d = np.load(f"data/single_copy_{name}.npz")
    r9 = {"pyramid": pyramid, "tiles": tiles}[name]()[0]
    M = ccnr_operator(r9); S = cover(M)
    eps = d["ro_eps"][0]; q = d["lam"]; rh = d["rhos"]
    a = linear_estimator(M, eps, S)
    comp = [np.diag(np.eye(16)[x]).astype(complex) for x in CODE9]
    states = []
    for i in range(len(q)):
        r = rh[i]
        if scen == "pesym":
            v = emb9(d["B"][:, i]); F = np.real(v.conj() @ r @ v); x = (1 - F) * 16 / 15
            r = (1 - x) * r + x * np.eye(16) / 16
        states.append(((1 - p) * q[i], r))
    states += [(p / 9, c) for c in comp]
    states = [(w, r) for w, r in states if w > 0]
    N = sec / US
    val, var = 0.0, 0.0
    wsum = sum(np.sqrt(w) for w, _ in states)
    for w, r in states:
        # distribution of settings (indices in SETTINGS) -> only selected
        idx = [SETTINGS.index(s) for s in S]
        P = probs_all(r, eps)[idx]
        n_state = N * np.sqrt(w) / wsum / len(S)            # shots on (state, setting), allocation ~ sqrt(w)
        for k in range(len(S)):
            m = a[k] @ P[k]
            val += w * m
            var += w ** 2 * (P[k] @ a[k] ** 2 - m ** 2) / n_state
    return dict(w=val, sd=np.sqrt(var), z=(val - 1) / np.sqrt(var), n_settings=len(S), settings=["".join(s) for s in S])


if __name__ == "__main__":
    out = {}
    for name in ("pyramid", "tiles"):
        for scen in ("aer", "pesym"):
            for sec in (5, 10, 25, 50, 100, 300, 600):
                for p in (0.0, 0.02, 0.04, 0.06, 0.08):
                    r = evaluate(name, sec, p, scen); out[f"{name}_{scen}_{sec}_{p}"] = r
                    if sec in (25, 100) and p in (0.0, 0.04, 0.06):
                        print(name, scen, sec, "s p", p, "in %.4f +- %.4f from %.1f (settings %d)" % (r["w"], r["sd"], r["z"], r["n_settings"]))
    json.dump(out, open("data/witness_ccnr9.json", "w"), indent=1)
