"""Additional numbers for the experimental section (compute-if-missing -> additional.json):
 (1) gap of product vectors F (eq:pvgap equation of work) of ideal icosahedral state: alternating minimization
     over complex product vectors, 400 starts; control: for separable state (product) F = 0;
 (2) cross-check between tiles: qubit bit correlations from different tiles at distance <= 2 on the graph of connections,
     in tomography circuits (as audit a7b.py; bits from data/ibm_bits_audit.npz audit, matching bitwise with authors' data).
Experiment and audit directories read-only."""
import json, os, sys, pickle
from collections import defaultdict
import numpy as np
sys.dont_write_bytecode = True
TU = os.path.dirname(os.path.abspath(__file__))
WARSZ = os.path.abspath(os.path.join(TU, ".."))
EXPD = os.path.join(WARSZ, "single_copy_experiment"); AUD = os.path.join(WARSZ, "single_copy_audit")
OUT = os.path.join(TU, "additional.json")
res = json.load(open(OUT)) if os.path.exists(OUT) else {}


def gap(P_ker, starts=400, seed=1):
    rng = np.random.default_rng(seed); best = np.inf
    for _ in range(starts):
        b = rng.normal(size=3) + 1j * rng.normal(size=3); b /= np.linalg.norm(b)
        for _ in range(200):
            Ma = np.einsum("ajbk,j,k->ab", P_ker.reshape(3, 3, 3, 3), b.conj(), b)
            w, v = np.linalg.eigh(Ma); a = v[:, 0]
            Mb = np.einsum("jakb,j,k->ab", P_ker.reshape(3, 3, 3, 3), a.conj(), a)
            w2, v2 = np.linalg.eigh(Mb); b = v2[:, 0]
        best = min(best, float(w2[0]))
    return best


if "F_ikosaedr" not in res:
    r = np.load(os.path.join(EXPD, "data", "ensemble4.npz"))["rho"]
    w, v = np.linalg.eigh(r); Pr = v[:, w > 1e-9] @ v[:, w > 1e-9].conj().T
    assert Pr.shape == (9, 9) and round(np.trace(Pr).real) == 4
    res["F_ikosaedr"] = gap(np.eye(9) - Pr)
    x = np.kron([1, 0, 0], [0, 1, 0]).astype(complex); y = np.kron([0, 0, 1], [1, 1, 0] / np.sqrt(2)).astype(complex)
    Ps = np.outer(x, x.conj()) + np.outer(y, y.conj())                    # check: range spread by products
    res["F_kontrola_separowalny"] = gap(np.eye(9) - Ps, starts=50)
    assert res["F_kontrola_separowalny"] < 1e-10
    json.dump(res, open(OUT, "w"), indent=1)
print("F ikosaedr =", res["F_ikosaedr"], " 1/9 =", 1 / 9)

if "ikosaedr" not in res:
    r = np.load(os.path.join(EXPD, "data", "ensemble4.npz"))["rho"]
    R = r.reshape(3, 3, 3, 3).transpose(0, 2, 1, 3).reshape(9, 9)
    rG = r.reshape(3, 3, 3, 3).transpose(2, 1, 0, 3).reshape(9, 9)
    res["ikosaedr"] = dict(sv_R=np.linalg.svd(R, compute_uv=False).round(12).tolist(), widmo=np.linalg.eigvalsh(r).round(12).tolist(),
                           widmo_TA=np.linalg.eigvalsh(rG).round(12).tolist(), rzeczywisty=bool(np.abs(r.imag).max() < 1e-14),
                           marg_A=np.trace(r.reshape(3, 3, 3, 3), axis1=1, axis2=3).round(12).tolist())
    json.dump(res, open(OUT, "w"), indent=1)
print("ikosaedr:", res["ikosaedr"]["sv_R"], res["ikosaedr"]["widmo_TA"])

if "przesluch" not in res:
    plan = json.load(open(os.path.join(EXPD, "plan", "plan.json"))); D = plan["design"]; N = D["N"]
    bi = np.load(os.path.join(AUD, "data", "ibm_bits_audit.npz"))
    bits_of = lambda c: np.unpackbits(bi[f"c{c:03d}"], axis=1)[:, ::-1][:, :4 * N].astype(float)
    t_ = pickle.load(open(os.path.join(EXPD, "data", "target_ibm_aachen.pkl"), "rb"))
    adj = defaultdict(set)
    for a, b in t_["cz"].keys():
        adj[a].add(b); adj[b].add(a)
    tiles = plan["tiles"]; phys = {(t, k): tiles[t][[1, 0, 2, 3][k]] for t in range(N) for k in range(4)}
    qp = [(t1, k1, t2, k2) for (t1, k1), x in phys.items() for (t2, k2), y in phys.items()
          if t1 < t2 and (y in adj[x] or (adj[x] & adj[y]))]
    zs = []
    for c, ci in enumerate(D["circuits"]):
        if ci["kind"] != "tomo":
            continue
        B = bits_of(c); n = B.shape[0]; B = B - B.mean(0); sd = B.std(0)
        for t1, k1, t2, k2 in qp:
            i, j = 4 * t1 + k1, 4 * t2 + k2
            if sd[i] > 0 and sd[j] > 0:
                zs.append(np.mean(B[:, i] * B[:, j]) / sd[i] / sd[j] * np.sqrt(n))
    z = np.array(zs)
    res["przesluch"] = dict(par_kubitow=len(qp), n_korelacji=len(z), sr_z=float(z.mean()), sd_z=float(z.std()),
                           max_abs_z=float(np.abs(z).max()))
    json.dump(res, open(OUT, "w"), indent=1)
print("przesluch:", res["przesluch"])
