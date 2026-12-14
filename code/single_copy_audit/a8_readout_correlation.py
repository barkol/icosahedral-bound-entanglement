"""Audit: is the product-readout model adequate? Calibration circuits: decomposition of 16 tile results vs product of edge terms
(test G, sum over tiles and circuits) + comparison of e from the task with e from IBM calibration."""
import json, numpy as np
from scipy.stats import chi2
from recon import *
K = load_K(); G = 0; dof = 0; worst = []
for c, t, pat in kal:
    k = K[c, t].astype(float); n = k.sum(); r1 = (k @ BITS) / n
    pr = np.prod(np.where(BITS == 1, r1, 1 - r1), axis=1) * n
    m = k > 0
    g = 2 * np.sum(k[m] * np.log(k[m] / np.maximum(pr[m], 1e-12))); d = int((pr > 0.5).sum()) - 1 - 4
    G += g; dof += max(d, 0); worst.append((g, c, t))
worst.sort(reverse=True)
e0, e1 = readout(K)
cal = json.load(open(SRC + "results/calibration_before_submission.json"))["qubits"]
diff = []
for t in range(N):
    for q in range(4):
        pq = str(plan["tiles"][t][[1, 0, 2, 3][q]])
        diff.append((e1[t, q] - cal[pq]["prob_meas0_prep1"], e0[t, q] - cal[pq]["prob_meas1_prep0"], t, pq))
d1 = np.array([a for a, b, *_ in diff]); d0 = np.array([b for a, b, *_ in diff])
out = dict(G=G, dof=dof, p=float(chi2.sf(G, dof)), najgorsze=[(round(g, 1), c, t) for g, c, t in worst[:5]],
           e1_zadanie_minus_IBM=dict(mediana=float(np.median(d1)), max=float(d1.max())), e0_zadanie_minus_IBM=dict(mediana=float(np.median(d0)), max=float(d0.max())))
json.dump(out, open("data/a8_results.json", "w"), indent=1, default=float); print(out)
