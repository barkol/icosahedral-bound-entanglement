"""PPT certificate of state in code (heralded by filter Pi_A x Pi_B) split into subspaces determined Z ABOVE
(from design, not data): V_r = range of ideal rho^Gamma (= rho for Pyramid, actual UPB), V_0 = UPB spread.
rho^Gamma = [[A, C], [C^+, B]] >= 0  <=  lambda_min(B) - ||C||^2 / lambda_min(A) > 0 (Schur complement, sufficient condition).
Blocks are linear functionals of data (no minimization over 9 directions -> less load than lambda_min of full matrix).
MC as in one_copy_stat (same data), compare with lambda_min(rho_c^Gamma). -> data/ppt_block_<state>_<scene>_<s>.json"""
import json, os, sys
import numpy as np
sys.path.insert(0, ".")
import single_copy_stat as J
from states import pyramid, tiles


def code9(r16):
    idx = [a + 4 * b for a in range(3) for b in range(3)]   # porzadek (a,b) -> 3a+b
    r9 = r16[np.ix_(idx, idx)]
    return r9 / np.trace(r9).real


def blocks(name):
    r, upb = {"pyramid": pyramid, "tiles": tiles}[name]()
    G = r.reshape(3, 3, 3, 3).transpose(2, 1, 0, 3).reshape(9, 9)
    w, V = np.linalg.eigh(G)
    Vr = V[:, w > 1e-9]                                          # zakres rho^Gamma (4)
    Q, _ = np.linalg.qr(np.array(upb).T)                         # UPB decomposition (5), orthonormalized
    assert np.abs(Vr.T @ Q).max() < 1e-9
    return Vr, Q


def cert(r9, Vr, Q):
    Gm = r9.reshape(3, 3, 3, 3).transpose(2, 1, 0, 3).reshape(9, 9)
    A = Vr.conj().T @ Gm @ Vr; B = Q.conj().T @ Gm @ Q; C = Vr.conj().T @ Gm @ Q
    lA = np.linalg.eigvalsh((A + A.conj().T) / 2).min(); lB = np.linalg.eigvalsh((B + B.conj().T) / 2).min()
    c2 = np.linalg.norm(C, 2) ** 2
    return float(lB - c2 / lA), float(np.linalg.eigvalsh((Gm + Gm.conj().T) / 2).min())


def run(name, scen, sec, p_grid=(0.0, 0.02, 0.04, 0.06), reps=300, frac_comp=0.06, seed=11):
    d = dict(np.load(f"data/single_copy_{name}.npz"))
    from circuits_be import emb9
    d["Bemb"] = [emb9(d["B"][:, i]) for i in range(d["B"].shape[1])]
    rng = np.random.default_rng(seed)
    q = d["lam"]; eps = d["ro_eps"][0]
    rhos = J.scenario(d, scen, rng)
    comp = [np.diag(np.eye(16)[x]).astype(complex) for x in J.CODE9]
    Pm = [J.probs_all(r, eps) for r in rhos]; Pc = [J.probs_all(r, eps) for r in comp]
    N = sec / J.US
    n_mem = np.maximum((N * (1 - frac_comp) * q / 81).astype(int), 1); n_cmp = max(int(N * frac_comp / 9 / 81), 1)
    Vr, Q = blocks(name)
    reff = sum(qq * r for qq, r in zip(q, rhos)); rc = sum(comp) / 9
    truth = {p: cert(code9((1 - p) * reff + p * rc), Vr, Q) for p in p_grid}
    res = {p: [] for p in p_grid}
    zz = J.SETTINGS.index(("Z", "Z", "Z", "Z"))
    for _ in range(reps):
        fm = [np.array([rng.multinomial(n, pp) / n for pp in P]) for n, P in zip(n_mem, Pm)]
        fc = [np.array([rng.multinomial(n_cmp, pp) / n_cmp for pp in P]) for P in Pc]
        eps_hat = np.zeros(4)
        for ix, x in enumerate(J.CODE9):
            for qb in range(4):
                bit = (x >> qb) & 1
                eps_hat[qb] += sum(fc[ix][zz][o] for o in range(16) if ((o >> qb) & 1) != bit) / 9
        em = sum(qq * J.pauli_exp(f, eps_hat) for qq, f in zip(q, fm)); ec = sum(J.pauli_exp(f, eps_hat) for f in fc) / 9
        for p in p_grid:
            res[p].append(cert(code9(J.rho_from((1 - p) * em + p * ec)), Vr, Q))
    out = dict(name=name, scen=scen, sec=sec, p={})
    for p in p_grid:
        a = np.array(res[p])
        out["p"][str(p)] = dict(truth_cert=truth[p][0], truth_lmin=truth[p][1], cert_mean=a[:, 0].mean(), cert_sd=a[:, 0].std(ddof=1),
                                z_cert=a[:, 0].mean() / a[:, 0].std(ddof=1), lmin_mean=a[:, 1].mean(), lmin_sd=a[:, 1].std(ddof=1),
                                z_lmin=a[:, 1].mean() / a[:, 1].std(ddof=1))
    return out


if __name__ == "__main__":
    os.makedirs("data/ppt_block", exist_ok=True)
    for name in ("pyramid",):
        for scen in ("aer", "pesym", "koher"):
            for sec in (100, 300, 600):
                f = f"data/ppt_block/{name}_{scen}_{sec}.json"
                if os.path.exists(f):
                    continue
                o = run(name, scen, sec)
                json.dump(o, open(f + ".tmp", "w"), indent=1); os.replace(f + ".tmp", f)
                for pk, v in o["p"].items():
                    print(name, scen, sec, "p", pk, "cert %.4f+-%.4f (z %.1f; prawda %.4f) | lmin %.4f+-%.4f (z %.1f; prawda %.4f)" % (
                        v["cert_mean"], v["cert_sd"], v["z_cert"], v["truth_cert"], v["lmin_mean"], v["lmin_sd"], v["z_lmin"],
                        v["truth_lmin"]), flush=True)
