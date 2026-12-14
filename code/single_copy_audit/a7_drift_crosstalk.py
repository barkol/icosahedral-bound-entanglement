"""Audit: (1) drift in task: repetition of CCNR witness settings in the same slot (different circuits/times), G homogeneity test;
(2) readout drift: qubits in the same state across different calibration circuits; (3) autocorrelation of shots (lag 1);
(4) cross-check: correlations of neighboring tiles in tomography circuits (G independence test, sum)."""
import json, numpy as np
from scipy.stats import chi2
from recon import *
K = load_K(); out = {}
bi = np.load("data/ibm_bits_audit.npz")
def bits_of(c):
    return np.unpackbits(bi[f"c{c:03d}"], axis=1)[:, ::-1][:, :4 * N]
def gtest(tab):
    tab = tab[:, tab.sum(0) > 0]
    e = tab.sum(1, keepdims=True) * tab.sum(0, keepdims=True) / tab.sum()
    m = tab > 0
    G = 2 * np.sum(tab[m] * np.log(tab[m] / e[m])); dof = (tab.shape[0] - 1) * (tab.shape[1] - 1)
    return G, dof
# (1)
Gs = 0; dofs = 0; per = []
for sl in range(len(slots)):
    b, t = slots[sl]
    rows = tomo[(tomo[:, 2] == b) & (tomo[:, 1] == t)]
    for s in np.unique(rows[:, 4]):
        cs = rows[rows[:, 4] == s, 0]
        if len(cs) > 1:
            G, dof = gtest(K[cs, t]); Gs += G; dofs += dof; per.append((G, dof, int(t), int(s)))
out["dryf_powtorzenia"] = dict(G=Gs, dof=dofs, p=float(chi2.sf(Gs, dofs)), n_testow=len(per))
pv = np.array([chi2.sf(g, d) for g, d, _, _ in per])
out["dryf_powtorzenia"]["n_p<1e-3"] = int((pv < 1e-3).sum())
out["dryf_powtorzenia"]["najgorsze"] = [dict(G=float(g), dof=d, kafelek=t, ust=s) for g, d, t, s in sorted(per, key=lambda x: -x[0] + x[1])[:5]]
# (2) calibration: qubit (t,q) in state 0 in two circuits -> compare e0; in state 1 -> e1
kc = [(c, t, pat) for c, t, pat in kal]
from collections import defaultdict
rec = defaultdict(list)
for c, t, pat in kc:
    r1 = K[c, t] @ BITS
    for q in range(4):
        rec[(t, q, pat[q])].append((c, r1[q] if pat[q] == "0" else 3100 - r1[q]))
Gk = 0; dk = 0; big = []
for (t, q, st), lst in rec.items():
    if len(lst) == 2:
        tab = np.array([[e, 3100 - e] for c, e in lst], float)
        G, dof = gtest(tab); Gk += G; dk += dof
        if chi2.sf(G, dof) < 1e-3: big.append(dict(kafelek=t, kubit_fiz=plan["tiles"][t][[1, 0, 2, 3][q]], stan=st, bledy=[int(e) for c, e in lst], obwody=[c for c, e in lst]))
out["dryf_odczytu"] = dict(G=Gk, dof=dk, p=float(chi2.sf(Gk, dk)), istotne=big)
# (3) lag-1 autocorrelation of bits in calibration circuits (steady state -> correlation should be ~0)
acs = []
for c, t, pat in kc:
    B = bits_of(c)
    for q in range(4):
        x = B[:, 4 * t + q].astype(float)
        if x.std() > 0:
            acs.append(np.corrcoef(x[:-1], x[1:])[0, 1])
acs = np.array(acs)
out["autokorelacja_lag1"] = dict(srednia=float(acs.mean()), z_sredniej=float(acs.mean() * np.sqrt(len(acs) * 3099)), max=float(acs.max()), n=len(acs))
# (4) cross-check: pairs of tiles adjacent on the grid (distance 2), G test on 16x16 after tomography circuits, sum
import pickle
tiles = plan["tiles"]
try:
    t_ = pickle.load(open(SRC + "data/target_ibm_aachen.pkl", "rb"))
    edges = {tuple(sorted(e)) for e in t_["cz"].keys()}
except Exception as e:
    edges = None; out["przesluch_blad"] = repr(e)
pairs = []
if edges:
    adj = defaultdict(set)
    for a, b in edges: adj[a].add(b); adj[b].add(a)
    for i in range(N):
        for j in range(i + 1, N):
            if any((adj[x] & adj[y]) or (y in adj[x]) for x in tiles[i] for y in tiles[j]):
                pairs.append((i, j))
Gx = 0; dx = 0; worstp = []
tomo_circ = [c for c, ci in enumerate(D["circuits"]) if ci["kind"] == "tomo"]
for c in tomo_circ:
    B = bits_of(c)
    X = [(B[:, 4 * t:4 * t + 4] * (1 << np.arange(4))).sum(1) for t in range(N)]
    for i, j in pairs:
        tab = np.zeros((16, 16)); np.add.at(tab, (X[i], X[j]), 1)
        tab = tab[tab.sum(1) > 0]
        G, dof = gtest(tab); Gx += G; dx += dof
out["przesluch"] = dict(par=len(pairs), G=Gx, dof=dx, z=(Gx - dx) / np.sqrt(2 * dx), uwaga="G at low counts is biased upward; z>0 moderate does not imply cross-check")
json.dump(out, open("data/a7_results.json", "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
