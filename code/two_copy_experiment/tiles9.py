"""Tiles on ibm_aachen (target snapshot, read only).

Step 1 (template): all connected 9-qubit subgraphs of the coupling graph that contain two disjoint 4-paths
(a1-a0-b0-b1, one per copy; the member preparation then needs no routing) plus one ancilla qubit; up to isomorphism.
For every shape and every role assignment (copy 1 path, copy 2 path, ancilla) the 2-copy circuit of the reference slot
(member 0, member 0, probe P0) is transpiled on that 9-qubit coupling map (opt. 3, 4 seeds); the template is the
(shape, roles) with the fewest CZ, ties -> 2q depth.
Step 2 (tiles): every embedding (subgraph monomorphism) of the template into the filtered coupling graph is a candidate
9-tile; candidate 4-tiles = 4-paths as in the BE experiment. MILP (HiGHS): lexicographically maximise the number of
9-tiles, then the number of 4-tiles, then minimise the cost; spacing: for every edge (q, q') of the device at most one
tile contains q or q' (disjoint tiles with >= 1 idle qubit in between).
Cost 9-tile = sum_edges n_cz(edge) e_cz + sum_q (T_circ/T1 + T_circ/T2) + 0.5 sum_measured e_ro; cost 4-tile as in BE.
Filters (as BE): CZ < 1 %, readout < 3 %, T1 > 80 µs, T2 > 50 µs.
-> data/template.json (template), data/tiles.json (tiles)."""
import collections, itertools, json, sys, time
import numpy as np
from common import DANE, LOGI, MUX, atomic_json, load_target, log_to, import_feas

log = log_to(LOGI / "tiles9.log")
CZ_MAX, RO_MAX, T1_MIN, T2_MIN = 0.01, 0.03, 80e-6, 50e-6
TAU4, TAU9 = 0.7e-6, 6.0e-6           # effective idle exposure per qubit (4-tile, 9-tile) in the cost


def graph(t):
    adj = collections.defaultdict(set)
    for (a, b) in t["cz"]:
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


def connected_subsets(adj, nodes, k):
    """ESU enumeration of connected induced k-subsets of the graph restricted to `nodes`."""
    nodes = set(nodes)
    out = []

    def ext(sub, extn, v):
        if len(sub) == k:
            out.append(frozenset(sub)); return
        extn = set(extn)
        while extn:
            w = extn.pop()
            nb = {u for u in adj[w] if u in nodes and u > v and u not in sub and all(u not in adj[s] for s in sub)}
            ext(sub | {w}, extn | nb, v)
    for v in sorted(nodes):
        ext({v}, {u for u in adj[v] if u in nodes and u > v}, v)
    return out


def p4_paths(adj, S):
    """Oriented 4-paths (a1, a0, b0, b1) inside the set S; both orientations are distinct role assignments."""
    out = []
    for a1 in S:
        for a0 in adj[a1] & S:
            for b0 in (adj[a0] & S) - {a1}:
                for b1 in (adj[b0] & S) - {a1, a0}:
                    out.append((a1, a0, b0, b1))
    return out


def role_assignments(adj, S):
    S = set(S)
    paths = p4_paths(adj, S)
    for p1 in paths:
        for p2 in paths:
            if set(p1) & set(p2):
                continue
            rest = S - set(p1) - set(p2)
            if len(rest) == 1:
                yield (next(iter(rest)),) + p1 + p2      # roles: anc, copy1 (a1,a0,b0,b1), copy2 (a1,a0,b0,b1)


def logical_layout(roles):
    """Logical qubit -> physical: 0 = anc, 1..4 = copy 1 [a0, a1, b0, b1], 5..8 = copy 2 [a0, a1, b0, b1]."""
    anc, c1, c2 = roles[0], roles[1:5], roles[5:9]
    tl = lambda p: [p[1], p[0], p[2], p[3]]
    return [anc] + tl(c1) + tl(c2)


def transpile_on(qc, roles, adj, seeds=(0, 1, 2, 3), basis=("rz", "sx", "x", "cz")):
    from qiskit import transpile
    from qiskit.transpiler import CouplingMap
    S = set(roles)
    edges = [(a, b) for a in S for b in adj[a] if b in S]
    best = None
    for sd in seeds:
        tq = transpile(qc, coupling_map=CouplingMap(edges), basis_gates=list(basis), optimization_level=3,
                       initial_layout=logical_layout(roles), seed_transpiler=20261004 + sd)
        key = (tq.count_ops().get("cz", 0), tq.depth(lambda i: len(i.qubits) == 2))
        if best is None or key < best[0]:
            best = (key, tq, sd)
    return best


def canon(adj, S):
    """Isomorphism class key of the induced tree/graph on S (sorted degree sequence + rustworkx check later)."""
    return tuple(sorted(len(adj[q] & S) for q in S))


def step1(t):
    import rustworkx as rx
    import probes, circuits as OB
    adj = graph(t)
    ok = {q for q in range(t.num_qubits) if qubit_ok(t, q)}
    S = probes.load(); P = S["probes"]["P0"]
    V = np.load(MUX / "data" / "ensemble4.npz")["V"].astype(complex)
    qc = OB.circ2(V[:, 0], V[:, 0], P["a"], P["b"], name="szablon")
    subs = connected_subsets(adj, ok, 9)
    log(f"connected 9-subsets (filters): {len(subs)}")
    classes = {}
    for s in subs:
        g = rx.PyGraph(); g.add_nodes_from(sorted(s)); ix = {q: i for i, q in enumerate(sorted(s))}
        g.add_edges_from_no_data([(ix[a], ix[b]) for a in s for b in adj[a] if b in s and a < b])
        key = canon(adj, s)
        lst = classes.setdefault(key, [])
        for rep in lst:
            if rx.is_isomorphic(rep[1], g):
                rep[2] += 1; break
        else:
            lst.append([s, g, 1])
    reps = [r for v in classes.values() for r in v]
    log(f"klas izomorfizmu: {len(reps)}")
    results = []
    for s, g, cnt in reps:
        ras = list(role_assignments(adj, s))
        if not ras:
            continue
        best = None
        t0 = time.time()
        for roles in ras:
            key, tq, sd = transpile_on(qc, roles, adj, seeds=(0, 1))
            if best is None or key < best[0]:
                best = (key, roles, sd)
        key, tq, sd = transpile_on(qc, best[1], adj)        # refine with 4 seeds
        results.append(dict(shape=sorted(s), degseq=canon(adj, s), count=cnt, n_roles=len(ras), roles=list(best[1]),
                            cz=key[0], d2q=key[1], seed=sd))
        log(f"  shape {canon(adj, s)} (occurrences {cnt}, assigned role {len(ras)}): CZ {key[0]}, depth 2q {key[1]} "
            f"[{time.time() - t0:.0f} s]")
    results.sort(key=lambda r: (r["cz"], r["d2q"], -r["count"]))
    best = results[0]
    edges = sorted({tuple(sorted((a, b))) for a in best["shape"] for b in adj[a] if b in best["shape"]})
    out = dict(template=best, candidates=results, edges=edges)
    atomic_json(DANE / "template.json", out)
    log(f"TEMPLATE: roles {best['roles']} CZ {best['cz']} depth 2q {best['d2q']}")
    return out


# ------------------------------------------------------------------------------------------------ step 2
def embeddings(t, adj, ok, tmpl):
    """All monomorphisms of the template graph (roles order) into the filtered coupling graph -> list of role tuples."""
    import rustworkx as rx
    roles = tmpl["template"]["roles"]
    ri = {q: i for i, q in enumerate(roles)}
    G = rx.PyGraph(); G.add_nodes_from(list(range(t.num_qubits)))
    G.add_edges_from_no_data([(a, b) for a in ok for b in adj[a] if b in ok and a < b
                              and cz_err(t, a, b) < CZ_MAX])
    H = rx.PyGraph(); H.add_nodes_from(list(range(9)))
    H.add_edges_from_no_data([(ri[a], ri[b]) for a, b in tmpl["edges"]])
    out = set()
    for m in rx.vf2_mapping(G, H, subgraph=True, induced=False, id_order=False):
        inv = {h: g for g, h in m.items()}
        out.add(tuple(inv[i] for i in range(9)))
    return sorted(out)


def cost9(t, roles, cz_per_edge, tmpl_roles):
    qp = t.qubit_properties
    m = {r: q for r, q in zip(tmpl_roles, roles)}
    e = sum(n * cz_err(t, m[a], m[b]) for (a, b), n in cz_per_edge.items())
    idle = sum(TAU9 / qp[q].t1 + TAU9 / min(qp[q].t2, 2 * qp[q].t1) for q in roles)
    lay = logical_layout(roles)
    ro = sum(t["measure"][(q,)].error for q in lay[:5])
    return dict(cost=e + idle + 0.5 * ro, eps_cz=e, eps_idle=idle, ro_sum=ro)


def cost4(t, p):
    a1, a0, b0, b1 = p
    qp = t.qubit_properties
    eg = 3 * cz_err(t, a1, a0) + cz_err(t, a0, b0) + 3 * cz_err(t, b0, b1)
    e1 = sum(4 * t["sx"][(q,)].error + TAU4 / qp[q].t1 + TAU4 / min(qp[q].t2, 2 * qp[q].t1) for q in p)
    ro = sum(t["measure"][(q,)].error for q in p)
    return dict(cost=eg + e1 + 0.5 * ro, eps_prep=eg + e1, ro_sum=ro)


def step2(t, tmpl, n9_max=None):
    from scipy.optimize import milp, LinearConstraint, Bounds
    from qiskit import qpy
    adj = graph(t)
    ok = {q for q in range(t.num_qubits) if qubit_ok(t, q)}
    # CZ count per template edge from the template ISA circuit
    import probes, circuits as OB
    S = probes.load(); P = S["probes"]["P0"]
    V = np.load(MUX / "data" / "ensemble4.npz")["V"].astype(complex)
    roles_t = tmpl["template"]["roles"]
    key, tq, sd = transpile_on(OB.circ2(V[:, 0], V[:, 0], P["a"], P["b"]), roles_t, adj, seeds=(tmpl["template"]["seed"],))
    cpe = collections.Counter()
    for ins in tq.data:
        if ins.operation.name == "cz":
            cpe[tuple(sorted(tq.find_bit(q).index for q in ins.qubits))] += 1
    E9 = embeddings(t, adj, ok, tmpl)
    c9 = [cost9(t, r, cpe, roles_t) for r in E9]
    P4 = {}
    for p in p4_paths(adj, ok):
        k = min(p, p[::-1])
        if max(cz_err(t, k[0], k[1]), cz_err(t, k[1], k[2]), cz_err(t, k[2], k[3])) < CZ_MAX:
            P4[k] = cost4(t, k)
    E4 = sorted(P4)
    log(f"candidates: 9-tiles {len(E9)}, 4-tiles {len(E4)}")
    cand = [("9", r) for r in E9] + [("4", p) for p in E4]
    cost = np.array([c["cost"] for c in c9] + [P4[p]["cost"] for p in E4])
    edges = {tuple(sorted((a, b))) for a in adj for b in adj[a]}
    sets = [set(r) for _, r in cand]
    rows = []
    for (u, v) in edges:
        r = np.array([1.0 if (u in s or v in s) else 0.0 for s in sets])
        if r.sum() > 1:
            rows.append(r)
    A = np.array(rows)
    is9 = np.array([1.0 if k == "9" else 0.0 for k, _ in cand])
    is4 = 1 - is9
    integ = np.ones(len(cand))
    # lexicographic: (1) max #9-tiles
    r1 = milp(-is9, constraints=[LinearConstraint(A, -np.inf, 1)], integrality=integ, bounds=Bounds(0, 1))
    n9 = int(round(-r1.fun))
    if n9_max is not None:
        n9 = min(n9, n9_max)
    # (2) max #4-tiles given n9
    r2 = milp(-is4, constraints=[LinearConstraint(A, -np.inf, 1), LinearConstraint(is9[None], n9, n9)],
              integrality=integ, bounds=Bounds(0, 1))
    n4 = int(round(-r2.fun))
    # (3) min cost given both
    r3 = milp(cost, constraints=[LinearConstraint(A, -np.inf, 1), LinearConstraint(is9[None], n9, n9),
                                 LinearConstraint(is4[None], n4, n4)], integrality=integ, bounds=Bounds(0, 1))
    if not r3.success:
        raise SystemExit("ERROR: MILP tiles")
    sel = [i for i in range(len(cand)) if r3.x[i] > 0.5]
    T9 = sorted([cand[i][1] for i in sel if cand[i][0] == "9"], key=lambda r: cost9(t, r, cpe, roles_t)["cost"])
    T4 = sorted([cand[i][1] for i in sel if cand[i][0] == "4"], key=lambda p: P4[p]["cost"])
    # independent check of disjointness + spacing
    occ = {}
    for i, s in enumerate([set(x) for x in T9 + T4]):
        for q in s:
            assert q not in occ, "tiles are not disjoint"
            occ[q] = i
    for q, i in occ.items():
        for nb in adj[q]:
            assert occ.get(nb, i) == i, ("no separation", q, nb)
    out = dict(n9=len(T9), n4=len(T4), n9_max_bez_ograniczen=int(round(-r1.fun)),
               kafelki9=[list(map(int, r)) for r in T9], kafelki4=[list(map(int, p)) for p in T4],
               koszt9=[cost9(t, r, cpe, roles_t) for r in T9], koszt4=[P4[p] for p in T4],
               cz_na_krawedz_szablonu={f"{a}-{b}": n for (a, b), n in cpe.items()},
               filtry=dict(cz=CZ_MAX, ro=RO_MAX, t1=T1_MIN, t2=T2_MIN), aktywne=len(occ))
    atomic_json(DANE / "tiles.json", out)
    log(f"PIECES: {len(T9)} x 9 (max {out['n9_max_bez_ograniczen']}), {len(T4)} x 4; active qubits {len(occ)}; "
        f"cost9 {np.round([c['cost'] for c in out['koszt9']], 3).tolist()}")
    return out


if __name__ == "__main__":
    t, tp = load_target()
    log(f"migawka {tp}")
    if "--krok2" not in sys.argv or not (DANE / "template.json").exists():
        tmpl = step1(t)
    else:
        tmpl = json.load(open(DANE / "template.json"))
    step2(t, tmpl)
