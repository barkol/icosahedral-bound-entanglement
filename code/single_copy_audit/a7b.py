import json, numpy as np
from collections import defaultdict
from recon import *
import pickle
bi = np.load("data/ibm_bits_audit.npz")
bits_of = lambda c: np.unpackbits(bi[f"c{c:03d}"], axis=1)[:, ::-1][:, :4 * N].astype(float)
# autocorrelation: which qubit
res = []
for c, t, pat in kal:
    B = bits_of(c)
    for q in range(4):
        x = B[:, 4 * t + q]
        if x.std() > 0:
            res.append((np.corrcoef(x[:-1], x[1:])[0, 1], c, t, q, x.mean()))
res.sort(reverse=True)
print("autokorelacja top:", [(round(a, 3), c, t, plan['tiles'][t][[1,0,2,3][q]], round(m, 3)) for a, c, t, q, m in res[:5]])
# cross-check: correlations of bits of neighboring qubit tiles (distance 1-2 on the graph), in tomography circuits
t_ = pickle.load(open(SRC + "data/target_ibm_aachen.pkl", "rb"))
adj = defaultdict(set)
for a, b in t_["cz"].keys(): adj[a].add(b); adj[b].add(a)
tiles = plan["tiles"]; phys = {(t, k): tiles[t][[1, 0, 2, 3][k]] for t in range(N) for k in range(4)}
qp = []
for (t1, k1), x in phys.items():
    for (t2, k2), y in phys.items():
        if t1 < t2 and (y in adj[x] or (adj[x] & adj[y])):
            qp.append((t1, k1, t2, k2, 1 if y in adj[x] else 2))
print("pair of qubits from different tiles at distance <=2:", len(qp), " w odl. 1:", sum(1 for x in qp if x[4] == 1))
zs = []
for c, ci in enumerate(D["circuits"]):
    if ci["kind"] != "tomo": continue
    B = bits_of(c); B = B - B.mean(0); sd = B.std(0)
    for t1, k1, t2, k2, d in qp:
        i, j = 4 * t1 + k1, 4 * t2 + k2
        if sd[i] > 0 and sd[j] > 0:
            zs.append((np.mean(B[:, i] * B[:, j]) / sd[i] / sd[j] * np.sqrt(3100), d, t1, t2))
z = np.array([a for a, *_ in zs])
print("correlations between tiles: n", len(z), "sr z", z.mean().round(3), "sd z", z.std().round(3), "max |z|", np.abs(z).max().round(2),
      "odsetek |z|>4:", (np.abs(z) > 4).mean())
