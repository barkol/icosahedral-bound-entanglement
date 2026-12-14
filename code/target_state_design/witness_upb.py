"""UPB witness (Terhal): W = sum_j |a_j b_j><a_j b_j| - eps_cert * Pi_kod(A) x Pi_kod(B); separable (also 4x4) -> Tr W >= 0.
eps_cert from DPS relaxation (data/eps_upb.json; k=2 = k=3 = numerical minimum to 1e-9).
Setting j: rotation (a_j, b_j) -> (0, 0), P_j = Pr(0000). P_kod from ZZZZ tomography setting. Readout mitigation: inverse
product of assignment matrix (calibration in task). Expected value and sigma analytically (binomially) for budget."""
import json, sys
import numpy as np
sys.path.insert(0, ".")
from target_backend import apply_readout

US = 293e-6
EPS = json.load(open("data/eps_upb.json"))


def inv_readout_row(eps, outcome=0):
    """matrix row (x)M^{-1} for result 'outcome' (mitigation Pr(outcome))."""
    rows = [np.linalg.inv(np.array([[1 - e, e], [e, 1 - e]])) for e in eps]
    v = np.zeros(16)
    for o in range(16):
        val = 1.0
        for q in range(4):
            val *= rows[q][(outcome >> q) & 1, (o >> q) & 1]
        v[o] = val
    return v


def evaluate(name, N_upb, p=0.0, scen="aer"):
    d = np.load(f"data/single_copy_{name}.npz")
    q = d["lam"]; eps = d["ro_eps"][0]; P = d["P_upb"]            # [member, j, 16] without readout
    e = EPS[name]["eps_dps_k2"]
    a = inv_readout_row(eps, 0)
    from circuits_be import emb9
    rh = d["rhos"]
    F = np.array([np.real(emb9(d["B"][:, i]).conj() @ rh[i] @ emb9(d["B"][:, i])) for i in range(len(q))])
    x = (1 - F) * 16 / 15
    code = [a_ + 4 * b_ for a_ in range(3) for b_ in range(3)]
    pc_i = np.array([np.real(np.trace(rh[i][np.ix_(code, code)])) for i in range(len(q))])
    if scen == "pesym":
        pc_i = (1 - x) * pc_i + x * 9 / 16
    nm, nj = P.shape[:2]
    n = N_upb * q[:, None] / nj * np.ones((nm, nj))               # shots on (member, j)
    val, var = 0.0, 0.0
    for i in range(nm):
        for j in range(nj):
            pr = P[i, j] / P[i, j].sum()
            if scen == "pesym":          # second noise portion: depolarization of 4 qubits with x = (1 - F_i) 16/15
                pr = (1 - x[i]) * pr + x[i] / 16
            po = apply_readout(pr, eps)
            m = (1 - p) * q[i] * (a @ po)
            val += m
            var += ((1 - p) * q[i]) ** 2 * (po @ a ** 2 - (a @ po) ** 2) / n[i, j]
    # domieszka I/9: sum_j <a_j b_j|I/9|a_j b_j> = 5/9
    val += p * 5 / 9
    Pcode = (1 - p) * float(q @ pc_i) + p          # Pr(kod_A, kod_B); from ZZZZ tomography (error negligible compared to sigma)
    W = val - e * Pcode
    return dict(W=W, sd=np.sqrt(var), z=-W / np.sqrt(var), eps_cert=e, N=N_upb, seconds=N_upb * US, P_code=Pcode,
                sumP=val, scen=scen)


if __name__ == "__main__":
    out = {}
    for name in ("pyramid", "tiles"):
        for scen in ("aer", "pesym"):
            for sec in (2, 5, 10, 25, 50, 100, 300, 600):
                for p in (0.0, 0.02, 0.04, 0.06):
                    r = evaluate(name, sec / US, p, scen)
                    out[f"{name}_{scen}_{sec}_{p}"] = r
                    if sec in (5, 25, 100):
                        print(name, scen, sec, "s p", p, "W %.5f +- %.5f  z %.1f  Pkod %.4f" % (r["W"], r["sd"], r["z"], r["P_code"]))
    json.dump(out, open("data/witness_upb.json", "w"), indent=1)
