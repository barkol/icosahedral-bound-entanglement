"""Full single-copy pipeline for new candidates with optimization/ (icosahedron 3x3, 4x4 state with max ||R||_1 = 3/2):\nensemble of vectors with Schmidt rank 2 -> ISA circuits (Aachen, layout 84-83-85-86) -> densities after noise (Aer) ->\nMC: CCNR witness (dedicated settings), tomography (81 settings) -> lambda_min(rho^Gamma), mixing I/d (d = 9 code / 16).\nType '33': truncated in code (00,01,10), PPT computed on state in code; '44': two qubits per side, no leakage.\nResults -> data/cand_<nazwa>.npz (densities), data/cand_<nazwa>_<scen>_<s>.json (MC). Resumeable."""
import itertools, json, os, sys, time
import numpy as np
from scipy.optimize import nnls, minimize
sys.path.insert(0, ".")
from states import realign
import single_copy_stat as J
from single_copy_analysis import SETTINGS, op4, linear_estimator
from circuits_be import emb9, rho16_to_AB, to_isa, n2q
from single_copy_states import LAYOUT, logical_dm
from qiskit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate

PERM_AB = [a + 4 * b for a in range(4) for b in range(4)]       # AB-indeks 4a+b -> logiczny a+4b


def to_logical16(vAB, kind):
    if kind == "33":
        return emb9(vAB)
    v = np.zeros(16, complex)
    for i, l in enumerate(PERM_AB):
        v[l] = vAB[i]
    return v


def op_logical(MAB, kind):
    if kind == "33":
        P = np.zeros((16, 9))
        for a in range(3):
            for b in range(3):
                P[a + 4 * b, 3 * a + b] = 1
        return P @ MAB @ P.T
    out = np.zeros((16, 16), complex)
    out[np.ix_(PERM_AB, PERM_AB)] = MAB
    return out


def ccnr_op(r, d):
    U, s, Vh = np.linalg.svd(realign(r, d, d))
    k = int(np.sum(s > 1e-10)); O = U[:, :k] @ Vh[:k]
    M = O.conj().reshape(d, d, d, d).transpose(1, 3, 0, 2).reshape(d * d, d * d)   # Tr[O^H R(rho)] = Tr[M rho]
    Mh = (M + M.conj().T) / 2
    assert abs(np.trace(Mh @ r).real - s.sum()) < 1e-9
    return Mh, s.sum()


def rank2_pool(E, d, n, rng):
    """Range points of Schmid rank <= 2 (min sum of squares s_3.. after complex conjugate, multi-start)."""
    k = E.shape[1]; out = []
    def f(x):
        c = x[:k] + 1j * x[k:]; v = E @ c / np.linalg.norm(c)
        s = np.linalg.svd(v.reshape(d, d), compute_uv=False)
        return np.sum(s[2:] ** 2)
    while len(out) < n:
        res = minimize(f, rng.standard_normal(2 * k), method="BFGS", options=dict(gtol=1e-12, maxiter=2000))
        if res.fun < 1e-14:
            c = res.x[:k] + 1j * res.x[k:]; out.append(c / np.linalg.norm(c))
    return np.array(out)


def ensemble(r, d, seed=3, pool=300):
    lam, E = np.linalg.eigh(r); E = E[:, lam > 1e-9]; k = E.shape[1]
    target = E.conj().T @ r @ E
    rng = np.random.default_rng(seed)
    P = rank2_pool(E, d, pool, rng)
    iu = np.triu_indices(k)
    rows = lambda X: np.concatenate([X[iu].real, X[iu].imag])
    A = np.array([rows(np.outer(c, c.conj())) for c in P]).T
    q, res = nnls(A, rows(target))
    keep = q > 1e-9
    V = E @ P[keep].T
    rr = sum(qq * np.outer(v, v.conj()) for qq, v in zip(q[keep], V.T))
    assert np.abs(rr - r).max() < 1e-8, ("ensemble does not reconstruct rho", np.abs(rr - r).max())
    return V, q[keep]


def schmidt2_any(vAB, d, name):
    U, s, Vh = np.linalg.svd(vAB.reshape(d, d))
    assert s[2:].max(initial=0) < 1e-6
    def comp(X):                      # unitary 4x4 on 2 qubits: columns 0..d-1 = X, |11> untouched for d = 3
        W = np.eye(4, dtype=complex); W[:d, :d] = X
        return W
    qc = QuantumCircuit(4, name=name)
    qc.ry(2 * np.arctan2(s[1], s[0]), 0); qc.cx(0, 2)
    qc.append(UnitaryGate(comp(U)), [0, 1]); qc.append(UnitaryGate(comp(Vh.T)), [2, 3])
    return qc


def prepare(name, r, kind):
    f = f"data/cand_{name}.npz"
    if os.path.exists(f):
        return dict(np.load(f))
    from target_backend import load_target, SnapBackend
    from qiskit.quantum_info import Statevector
    t = load_target("ibm_aachen"); bk = SnapBackend(t)
    d = 3 if kind == "33" else 4
    V, q = ensemble(r, d)
    rhos, cz, Bemb = [], [], []
    for i in range(V.shape[1]):
        qc = schmidt2_any(V[:, i], d, f"{name}{i}")
        v16 = to_logical16(V[:, i], kind)
        assert abs(abs(np.vdot(v16, Statevector(qc).data)) - 1) < 1e-8
        isa = to_isa(qc, bk, layout=LAYOUT)
        rr, fl = logical_dm(isa, t)
        rhos.append(rr); cz.append(n2q(isa)); Bemb.append(v16)
    from target_backend import readout_eps
    out = dict(q=q, V=V, rhos=np.array(rhos), cz=np.array(cz), Bemb=np.array(Bemb), ro_eps=np.array(readout_eps(t, fl)))
    np.savez(f + ".tmp.npz", **out); os.replace(f + ".tmp.npz", f)
    print(name, "zespol", len(q), "CZ", cz, flush=True)
    return out


def cover(M16):
    P = [p for p in itertools.product("IXYZ", repeat=4) if abs(np.trace(M16 @ op4(p))) > 1e-10]
    need, chosen = set(P), []
    while need:
        best = max(SETTINGS, key=lambda s: sum(all(p[q] in ("I", s[q]) for q in range(4)) for p in need))
        need -= {p for p in need if all(p[q] in ("I", best[q]) for q in range(4))}; chosen.append(best)
    return chosen


def ptmin_kind(r16, kind):
    if kind == "33":
        return J.pt_min_code(r16)
    return J.pt_min(r16)


def mc(name, r, kind, scen, sec, p_grid, reps=300, frac_comp=0.06, frac_ccnr=0.25, seed=5):
    out_f = f"data/cand_{name}_{scen}_{sec}.json"
    if os.path.exists(out_f):
        return json.load(open(out_f))
    D = prepare(name, r, kind)
    d = 3 if kind == "33" else 4
    MAB, s1 = ccnr_op(r, d); M = op_logical(MAB, kind)
    S = cover(M); idxS = [SETTINGS.index(s) for s in S]
    eps = D["ro_eps"]; q = D["q"]; rhos = D["rhos"]
    rng = np.random.default_rng(seed)
    if scen in ("pesym", "koher"):
        rh = []
        for v, rr in zip(D["Bemb"], rhos):
            F = np.real(v.conj() @ rr @ v); x = (1 - F) * 16 / 15; rh.append((1 - x) * rr + x * np.eye(16) / 16)
        rhos = np.array(rh)
    if scen == "koher":            # + constant continuous error ~1% uncertainty (like jedna_kopia_stat.scenario), same H
        hr = np.random.default_rng(7)
        H = sum(hr.standard_normal() * op4(P) for P in itertools.product("IXYZ", repeat=4) if 0 < sum(c != "I" for c in P) <= 2)
        H /= np.linalg.norm(H, 2); w_, V_ = np.linalg.eigh(H)
        U = V_ @ np.diag(np.exp(-1j * 0.10 * w_)) @ V_.conj().T
        rhos = np.array([U @ x @ U.conj().T for x in rhos])
    comp_idx = J.CODE9 if kind == "33" else list(range(16))
    comp = [np.diag(np.eye(16)[x]).astype(complex) for x in comp_idx]
    nc = len(comp)
    Pm = [J.probs_all(rr, eps) for rr in rhos]; Pc = [J.probs_all(rr, eps) for rr in comp]
    N = sec / J.US
    Nt = N * (1 - frac_ccnr); Nw = N * frac_ccnr
    n_mem = np.maximum((Nt * (1 - frac_comp) * q / 81).astype(int), 1); n_cmp = max(int(Nt * frac_comp / nc / 81), 1)
    # dedicated CCNR witness block (settings S), allocation ~ sqrt(weight) among members and computational stations for p from grid: here p=p_w
    a_w = linear_estimator(M, eps, S)
    reff = sum(qq * x for qq, x in zip(q, rhos)); rc = sum(comp) / nc
    truth = {p: dict(w=float(np.trace(M @ ((1 - p) * reff + p * rc)).real), ptmin=ptmin_kind((1 - p) * reff + p * rc, kind))
             for p in p_grid}
    # sigma of dedicated witness (analytically) for each p
    wd = {}
    for p in p_grid:
        sts = [((1 - p) * qq, P) for qq, P in zip(q, Pm)] + [(p / nc, P) for P in Pc]
        sts = [(w, P) for w, P in sts if w > 0]
        ws = sum(np.sqrt(w) for w, _ in sts); var = 0.0; val = 0.0
        for w, P in sts:
            n = Nw * np.sqrt(w) / ws / len(S)
            for kk, ii in enumerate(idxS):
                m = a_w[kk] @ P[ii]; val += w * m; var += w ** 2 * (P[ii] @ a_w[kk] ** 2 - m ** 2) / n
        wd[p] = (val, np.sqrt(var))
    zz = SETTINGS.index(("Z", "Z", "Z", "Z"))
    res = {p: dict(w=[], pt=[]) for p in p_grid}
    for _ in range(reps):
        fm = [np.array([rng.multinomial(n, pp) / n for pp in P]) for n, P in zip(n_mem, Pm)]
        fc = [np.array([rng.multinomial(n_cmp, pp) / n_cmp for pp in P]) for P in Pc]
        eps_hat = np.zeros(4)
        for ix, x in enumerate(comp_idx):
            for qb in range(4):
                bit = (x >> qb) & 1
                eps_hat[qb] += sum(fc[ix][zz][o] for o in range(16) if ((o >> qb) & 1) != bit) / nc
        em = sum(qq * J.pauli_exp(f, eps_hat) for qq, f in zip(q, fm)); ec = sum(J.pauli_exp(f, eps_hat) for f in fc) / nc
        for p in p_grid:
            rho = J.rho_from((1 - p) * em + p * ec)
            res[p]["w"].append(float(np.trace(M @ rho).real)); res[p]["pt"].append(ptmin_kind(rho, kind))
    out = dict(name=name, kind=kind, scen=scen, sec=sec, S1_ideal=float(s1), n_members=int(len(q)), cz=D["cz"].tolist(),
               n_ccnr_settings=len(S), frac_ccnr=frac_ccnr, p={})
    for p in p_grid:
        w = np.array(res[p]["w"]); pt = np.array(res[p]["pt"])
        out["p"][str(p)] = dict(truth=truth[p], w_tomo=w.mean(), w_tomo_sd=w.std(ddof=1), w_ded=wd[p][0], w_ded_sd=wd[p][1],
                                z_ded=(wd[p][0] - 1) / wd[p][1], pt_mean=pt.mean(), pt_sd=pt.std(ddof=1), z_pt=pt.mean() / pt.std(ddof=1))
    json.dump(out, open(out_f + ".tmp", "w"), indent=1); os.replace(out_f + ".tmp", out_f)
    return out


if __name__ == "__main__":
    B = np.load("optimisation/best_states.npz")
    cands = [("ikosaedr", B["ref_ikosaedr"].real, "33", (0.0, 0.04, 0.08, 0.12, 0.16)),
             ("max44", B["ccnrdelta_44_d0.0"], "44", (0.0, 0.1, 0.2, 0.25, 0.3, 0.35))]
    sel = [a for a in sys.argv[1:]]
    for name, r, kind, pg in cands:
        if sel and name not in sel:
            continue
        r = (r + r.conj().T) / 2; r /= np.trace(r).real
        for scen in ("aer", "pesym", "koher"):
            for sec in (100, 300, 600):
                t0 = time.time()
                o = mc(name, r, kind, scen, sec, pg)
                for pk, v in o["p"].items():
                    print(name, scen, sec, "s p=%s: w_ded %.4f+-%.4f (z %.1f) | PPT %.4f+-%.4f (z %.1f; prawda %.4f) | w_true %.4f [%.0fs]" % (
                        pk, v["w_ded"], v["w_ded_sd"], v["z_ded"], v["pt_mean"], v["pt_sd"], v["z_pt"], v["truth"]["ptmin"],
                        v["truth"]["w"], time.time() - t0), flush=True)
