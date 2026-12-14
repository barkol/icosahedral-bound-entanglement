"""Selection of disjoint 4-qubit tiles on ibm_aachen (snapshot target, read-only).
Tile = path a1-a0-b0-b1 in the device graph (circuit perimeter: CX a0->b0 + U_A on (a0,a1) + U_B on (b0,b1), 7 CZ:
3 on edge a1-a0, 1 on a0-b0, 3 on b0-b1). Tiles separated by >= 1 unused qubit (no qubit of a tile
neighbors a qubit of another tile). Ranking: estimated preparation error
  eps_prep = 3 cz(a1,a0) + cz(a0,b0) + 3 cz(b0,b1) + sum_q [4 sx_q + tau/T1_q + tau/T2_q],  tau = 0.7 µs,
plus 0.5 * sum of read errors (read is mitigated, so mainly counted via variances).
Filters: CZ < 1 %, read < 3 %, T1 > 80 µs, T2 > 50 µs.
Selection: MILP (HiGHS) - for each N minimal total cost; constraint: for each edge (q,q') at most one
tile contains q or q' (exactly the disjointness with separation condition). -> data/tiles.json"""
import collections, itertools, json, sys
import numpy as np
from common import DANE, atomic_json, load_target_snapshot

TAU = 0.7e-6
CZ_MAX, RO_MAX, T1_MIN, T2_MIN = 0.01, 0.03, 80e-6, 50e-6


def graph(t):
    adj = collections.defaultdict(set)
    for (a, b), pr in t["cz"].items():
        adj[a].add(b); adj[b].add(a)
    return adj


def cz_err(t, a, b):
    p = t["cz"].get((a, b)) or t["cz"].get((b, a))
    return p.error if p is not None and p.error is not None else 1.0


def qubit_ok(t, q):
    qp = t.qubit_properties[q]
    ro = t["measure"][(q,)].error
    return (ro is not None and ro < RO_MAX and qp.t1 is not None and qp.t1 > T1_MIN and qp.t2 is not None
            and qp.t2 > T2_MIN and t["sx"][(q,)].error is not None)


def path_cost(t, p):
    a1, a0, b0, b1 = p
    qp = t.qubit_properties
    eg = 3 * cz_err(t, a1, a0) + cz_err(t, a0, b0) + 3 * cz_err(t, b0, b1)
    e1 = sum(4 * t["sx"][(q,)].error + TAU / qp[q].t1 + TAU / min(qp[q].t2, 2 * qp[q].t1) for q in p)
    ro = sum(t["measure"][(q,)].error for q in p)
    return dict(eps_prep=eg + e1, ro_sum=ro, cost=eg + e1 + 0.5 * ro,
                cz=[cz_err(t, a1, a0), cz_err(t, a0, b0), cz_err(t, b0, b1)],
                ro=[t["measure"][(q,)].error for q in p],
                t1_us=[qp[q].t1 * 1e6 for q in p], t2_us=[qp[q].t2 * 1e6 for q in p])


def all_paths(t):
    adj = graph(t)
    ok = {q for q in range(t.num_qubits) if qubit_ok(t, q)}
    out = {}
    for a1 in ok:
        for a0 in adj[a1] & ok:
            for b0 in (adj[a0] & ok) - {a1}:
                for b1 in (adj[b0] & ok) - {a1, a0}:
                    p = (a1, a0, b0, b1)
                    key = min(p, p[::-1])
                    if key in out:
                        continue
                    if max(cz_err(t, a1, a0), cz_err(t, a0, b0), cz_err(t, b0, b1)) >= CZ_MAX:
                        continue
                    out[key] = path_cost(t, key)
    return out, adj


def solve(t, paths, adj, N=None):
    from scipy.optimize import milp, LinearConstraint, Bounds
    keys = list(paths)
    c = np.array([paths[k]["cost"] for k in keys])
    edges = {tuple(sorted((a, b))) for a in adj for b in adj[a]}
    rows = []
    for (u, v) in edges:
        r = np.array([1.0 if (u in k or v in k) else 0.0 for k in keys])
        if r.sum() > 1:
            rows.append(r)
    A = np.array(rows)
    cons = [LinearConstraint(A, -np.inf, 1)]
    integ = np.ones(len(keys))
    if N is None:            # maximum number of tiles
        res = milp(-np.ones(len(keys)) + 1e-4 * c, constraints=cons, integrality=integ, bounds=Bounds(0, 1))
    else:
        cons.append(LinearConstraint(np.ones((1, len(keys))), N, N))
        res = milp(c, constraints=cons, integrality=integ, bounds=Bounds(0, 1))
    if not res.success:
        return None
    sel = [keys[i] for i in range(len(keys)) if res.x[i] > 0.5]
    # check disjointness with separation
    occ = {}
    for i, k in enumerate(sel):
        for q in k:
            assert q not in occ, "tiles are not disjoint"
            occ[q] = i
    for i, k in enumerate(sel):
        for q in k:
            for nb in adj[q]:
                assert occ.get(nb, i) == i, ("no separation", k, nb)
    return sorted(sel, key=lambda k: paths[k]["cost"])


def main(target_path=None, Ns=(10, 15, 20, 25, 30)):
    t, tp = load_target_snapshot(target_path)
    paths, adj = all_paths(t)
    print(f"snapshot {tp.name}: P4 paths after filters {len(paths)}", flush=True)
    best = solve(t, paths, adj, None)
    nmax = len(best)
    print("maximum number of tiles:", nmax, flush=True)
    out = dict(target=str(tp), n_paths=len(paths), n_max=nmax, filters=dict(cz=CZ_MAX, ro=RO_MAX, t1=T1_MIN, t2=T2_MIN),
               wybory={})
    for N in sorted(set([n for n in Ns if n <= nmax] + [nmax])):
        sel = solve(t, paths, adj, N)
        st = [paths[k] for k in sel]
        e = np.array([s["eps_prep"] for s in st]); r = np.array([s["ro_sum"] for s in st])
        out["wybory"][str(N)] = dict(kafelki=[list(k) for k in sel], eps_prep=e.tolist(), ro_sum=r.tolist(),
                                     szczegoly=st, eps_mean=float(e.mean()), eps_max=float(e.max()),
                                     ro_mean=float(r.mean()), ro_max=float(r.max()))
        print(f"N={N:3d}: eps_prep mean {e.mean():.4f} max {e.max():.4f} | read sum mean {r.mean():.4f} "
              f"max {r.max():.4f}", flush=True)
    atomic_json(DANE / "tiles.json", out)
    return out


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
