"""Stage 3: Monte Carlo of the full single-copy pipeline at a given shot budget (ibm_aachen, 293 us/shot).
Data: for every ensemble member (q_i) 81 Pauli settings (tomography); 16 computational states in 81 settings
(admixture I/16 = parameter p in the processing, like the Werner p of the companion paper; their ZZZZ also serves for the readout
calibration in the same job); optionally 5 UPB settings per member. Estimators: W_CCNR (linear, readout mitigation),
lambda_min(rho^Gamma) and ||R||_1 from linear tomography, W_UPB. Noise scenarios: 'aer' (model from the target), 'pesym'
(infidelity x2), 'koher' (pesym + coherent error).
Output -> data/stat_<stan>_<scen>.json (resumable: every budget separately in data/stat_parts/)."""
import itertools, json, os, sys, time
import numpy as np
sys.path.insert(0, ".")
from single_copy_analysis import (SETTINGS, op4, rot, parity_vec, ccnr_operator, pt_min, r1_44, code_proj16, EPS)
from target_backend import apply_readout
from states import pyramid, tiles

US = 293e-6
PAULIS = list(itertools.product("IXYZ", repeat=4))
OPS = np.array([op4(P) for P in PAULIS])                       # 256 x 16 x 16
SUPP = [[q for q in range(4) if P[q] != "I"] for P in PAULIS]
COMP = [[i for i, s in enumerate(SETTINGS) if all(s[q] == P[q] for q in sp)] for P, sp in zip(PAULIS, SUPP)]
PAR = np.array([parity_vec(sp) for sp in SUPP])                 # 256 x 16
ROT = np.array([rot(s) for s in SETTINGS])


def probs_all(rho16, eps):
    out = np.empty((81, 16))
    for i, U in enumerate(ROT):
        p = np.clip(np.real(np.einsum("ij,jk,ik->i", U, rho16, U.conj())), 0, None)
        out[i] = apply_readout(p / p.sum(), eps)
    return out


def pauli_exp(freqs, eps_hat):
    """freqs [81,16] -> <P> (256) with readout mitigation."""
    e = np.empty(256)
    for k in range(256):
        if not SUPP[k]:
            e[k] = 1.0; continue
        fac = np.prod([1 - 2 * eps_hat[q] for q in SUPP[k]])
        e[k] = np.mean(freqs[COMP[k]] @ PAR[k]) / fac
    return e


def rho_from(e):
    return np.tensordot(e, OPS, axes=1) / 16


def scenario(d, scen, rng):
    rhos = np.array(d["rhos"])
    if scen in ("pesym", "koher"):
        out = []
        for i, r in enumerate(rhos):
            v = d["Bemb"][i]
            F = np.real(v.conj() @ r @ v)
            x = (1 - F) * 16 / 15                       # second identical noise portion (depolarization of 4 qubits)
            out.append((1 - x) * r + x * np.eye(16) / 16)
        rhos = np.array(out)
    if scen == "koher":
        # coherent error: constant (systematic) rotation exp(-i eps H), random 2-local H, same for all circuits
        H = sum(rng.standard_normal() * op4(P) for P in PAULIS if 0 < sum(c != "I" for c in P) <= 2)
        H /= np.linalg.norm(H, 2)
        w, V = np.linalg.eigh(H)
        U = V @ np.diag(np.exp(-1j * 0.10 * w)) @ V.conj().T     # ~1% niewiernosci
        rhos = np.array([U @ r @ U.conj().T for r in rhos])
    return rhos


CODE9 = [a + 4 * b for a in range(3) for b in range(3)]


def pt_min_code(r16):
    """lambda_min[(Pi r Pi / Tr)^Gamma] on 3x3 code subspace (state after local filter Pi_A x Pi_B, heralded)."""
    from circuits_be import rho16_to_AB
    idx = [a * 3 + b for a in range(3) for b in range(3)]
    r9 = np.zeros((9, 9), complex)
    for i, (a, b) in enumerate([(a, b) for a in range(3) for b in range(3)]):
        for j, (c, e) in enumerate([(a, b) for a in range(3) for b in range(3)]):
            r9[i, j] = r16[a + 4 * b, c + 4 * e]
    r9 /= np.trace(r9).real
    return float(np.linalg.eigvalsh(r9.reshape(3, 3, 3, 3).transpose(2, 1, 0, 3).reshape(9, 9)).min())


def run(name, scen, N_tot, frac_comp=0.06, p_grid=(0.0, 0.02, 0.04, 0.06, 0.08), reps=300, seed=7):
    d = dict(np.load(f"data/single_copy_{name}.npz"))
    from circuits_be import emb9
    d["Bemb"] = [emb9(d["B"][:, i]) for i in range(d["B"].shape[1])]
    r9 = {"pyramid": pyramid, "tiles": tiles}[name]()[0]
    M = ccnr_operator(r9)
    mvec = np.array([np.trace(M @ O).real / 16 for O in OPS])   # W = sum_P mvec_P <P>
    rng = np.random.default_rng(seed)
    q = d["lam"]; eps = d["ro_eps"][0]
    rhos = scenario(d, scen, rng)
    comp = [np.diag(np.eye(16)[x]).astype(complex) for x in CODE9]      # mixing I/9 on code
    Pm = [probs_all(r, eps) for r in rhos]
    Pc = [probs_all(r, eps) for r in comp]
    n_mem = np.maximum((N_tot * (1 - frac_comp) * q / 81).astype(int), 1)       # shots on (member, setting)
    n_cmp = max(int(N_tot * frac_comp / 9 / 81), 1)
    used = n_mem.sum() * 81 + n_cmp * 9 * 81
    # truth (no statistical noise) for p
    reff = sum(qq * r for qq, r in zip(q, rhos)); rc = sum(comp) / 9
    mix = lambda p: (1 - p) * reff + p * rc
    truth = {p: dict(w=float(np.trace(M @ mix(p)).real), ptmin=pt_min(mix(p)), ptmin_code=pt_min_code(mix(p)),
                     r1=r1_44(mix(p))) for p in p_grid}
    res = {p: dict(w=[], ptmin=[], ptc=[], r1=[]) for p in p_grid}
    for _ in range(reps):
        fm = [np.array([rng.multinomial(n, pp) / n for pp in P]) for n, P in zip(n_mem, Pm)]
        fc = [np.array([rng.multinomial(n_cmp, pp) / n_cmp for pp in P]) for P in Pc]
        # calibration of reading in task: setting ZZZZ (index 80) computational stations
        zz = SETTINGS.index(("Z", "Z", "Z", "Z"))
        eps_hat = np.zeros(4)
        for ix, x in enumerate(CODE9):
            for qb in range(4):
                bit = (x >> qb) & 1
                flip = sum(fc[ix][zz][o] for o in range(16) if ((o >> qb) & 1) != bit)
                eps_hat[qb] += flip / 9
        em = sum(qq * pauli_exp(f, eps_hat) for qq, f in zip(q, fm))
        ec = sum(pauli_exp(f, eps_hat) for f in fc) / 9
        for p in p_grid:
            e = (1 - p) * em + p * ec
            rho = rho_from(e)
            res[p]["w"].append(float(mvec @ e))
            res[p]["ptmin"].append(pt_min(rho))
            res[p]["ptc"].append(pt_min_code(rho))
            res[p]["r1"].append(r1_44(rho))
    out = dict(name=name, scen=scen, N_tot=int(N_tot), used=int(used), seconds=used * US, n_mem=n_mem.tolist(), n_cmp=n_cmp,
               p={})
    for p in p_grid:
        w = np.array(res[p]["w"]); pt = np.array(res[p]["ptmin"]); r1 = np.array(res[p]["r1"]); ptc = np.array(res[p]["ptc"])
        out["p"][str(p)] = dict(truth=truth[p], w_mean=w.mean(), w_sd=w.std(ddof=1), z_w=(w.mean() - 1) / w.std(ddof=1),
                                ptmin_mean=pt.mean(), ptmin_sd=pt.std(ddof=1),
                                ptc_mean=ptc.mean(), ptc_sd=ptc.std(ddof=1), r1_mean=r1.mean(), r1_sd=r1.std(ddof=1),
                                z_r1=(r1.mean() - 1) / r1.std(ddof=1))
    return out


if __name__ == "__main__":
    os.makedirs("data/stat_parts", exist_ok=True)
    names = [a for a in sys.argv[1:] if not a.startswith("-")] or ["pyramid", "tiles"]
    for name in names:
        for scen in ("aer", "pesym", "koher"):
            for sec in (25, 50, 100, 300, 600):
                f = f"data/stat_parts/{name}_{scen}_{sec}.json"
                if os.path.exists(f):
                    continue
                t0 = time.time()
                o = run(name, scen, sec / US)
                tmp = f + ".tmp"; json.dump(o, open(tmp, "w"), indent=1); os.replace(tmp, f)
                p0 = o["p"]["0.0"]
                for pk, pv in o["p"].items():
                    print(name, scen, sec, "s p=%s: w %.4f+-%.4f (z %.1f) ptmin16 %.4f+-%.4f ptmin_kod %.4f+-%.4f (prawda %.4f) [%.0fs]" % (
                        pk, pv["w_mean"], pv["w_sd"], pv["z_w"], pv["ptmin_mean"], pv["ptmin_sd"], pv["ptc_mean"], pv["ptc_sd"],
                        pv["truth"]["ptmin_code"], time.time() - t0), flush=True)
