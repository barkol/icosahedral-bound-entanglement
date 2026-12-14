"""Selection of 4 qubits (path a1-a0-b0-b1 in device graph) on ibm_aachen: minimum sum of CZ errors (3) + readout (4) + sx (4)."""
import collections, itertools, json, sys
sys.path.insert(0, ".")
from target_backend import load_target


def best_paths(t, top=5):
    adj = collections.defaultdict(set)
    for (a, b), pr in t["cz"].items():
        if pr is not None and pr.error is not None and pr.error < 0.05:
            adj[a].add(b); adj[b].add(a)
    cz = lambda a, b: (t["cz"].get((a, b)) or t["cz"].get((b, a))).error
    ro = lambda q: t["measure"][(q,)].error
    sx = lambda q: t["sx"][(q,)].error
    out = []
    for q0 in adj:
        for q1 in adj[q0]:
            for q2 in adj[q1] - {q0}:
                for q3 in adj[q2] - {q0, q1}:
                    if q0 > q3:
                        continue
                    path = (q0, q1, q2, q3)
                    cost = cz(q0, q1) + cz(q1, q2) + cz(q2, q3) + sum(ro(q) + sx(q) for q in path)
                    out.append((cost, path))
    out.sort()
    return out[:top]


if __name__ == "__main__":
    t = load_target("ibm_aachen")
    for c, p in best_paths(t, 8):
        print(round(c, 5), p, [round(t["measure"][(q,)].error, 4) for q in p])
