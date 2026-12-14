"""Analysis of the purification experiment on ibm_kingston (section "Purified state on ibm_kingston").

Reads   data/hardware_ibm_kingston_purification/{design.json, stage1_*_counts.npz, stage2_*_counts.npz}
Writes  data/hardware_ibm_kingston_purification/analysis.json   (all numbers quoted in the paper)
        figures/fig3_purified_state/data/fig3.npz (figure cache)

Estimator: linear inversion with product readout mitigation (four calibration circuits of the same job), average over
the tiles, projection onto the qutrit code subspace {|00>, |01>, |10>} of each pair of qubits.
omega = Tr(P_K rho_c); separable states obey omega >= 1/9.  lambda = smallest eigenvalue of rho_c^{T_A}.
Twirl: average of rho_c over the 60 operators D(g) (x) D'(g) of the icosahedral group, under which P_K is invariant.
Tiles listed under tiles_excluded_from_analysis in design.json are not analysed.
Two-stage bootstrap: tiles with replacement, then shots of every circuit and tile (calibration included).
Usage: python analyze.py [B_stage2=2000]
"""
import itertools, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..", "..")
DATA = os.path.join(ROOT, "data", "hardware_ibm_kingston_purification"); FIGDATA = os.path.join(ROOT, "figures", "fig3_purified_state", "data")
SEED = 20261210

# ---------------------------------------------------------------- target state and encoding
PHI = (1 + np.sqrt(5)) / 2
V = np.array([[0, 1, PHI], [0, -1, PHI], [1, PHI, 0], [-1, PHI, 0], [PHI, 0, 1], [PHI, 0, -1]], float); V /= np.linalg.norm(V, axis=1)[:, None]
SIGMA = [0, 1, 4, 5, 3, 2]
PSI = np.array([np.kron(V[k], V[SIGMA[k]]) for k in range(6)])
PK = (5 / 6) * sum(np.outer(p, p) for p in PSI)                      # projector onto the kernel of rho_ico (rank 5)
P4 = np.eye(9) - PK                                                   # projector onto its range (rank 4)
ENC = np.zeros((4, 3)); ENC[0, 0] = ENC[1, 1] = ENC[2, 2] = 1         # qutrit -> two qubits
ENC2 = np.kron(ENC, ENC); PI_CODE = ENC2 @ ENC2.T; PK16 = ENC2 @ PK @ ENC2.T
PAU = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1., -1.])]
BITS = np.array([[(o >> (3 - i)) & 1 for i in range(4)] for o in range(16)])


def kron(*ms):
    out = np.array([[1.]])
    for m in ms: out = np.kron(out, m)
    return out


def pt_A(rho, dA, dB):
    return rho.reshape(dA, dB, dA, dB).transpose(2, 1, 0, 3).reshape(dA * dB, dA * dB)


def compatible(P, settings):
    return [s for s, b in enumerate(settings) if all(P[i] == 0 or P[i] == b[i] + 1 for i in range(4))]


def functional(Op, settings):
    """A[s, o] with Tr(Op rho) = sum_{s,o} A[s,o] f_s[o]; every Pauli term is averaged over the compatible settings."""
    A = np.zeros((len(settings), 16))
    for P in itertools.product(range(4), repeat=4):
        c = np.real(np.trace(kron(*[PAU[i] for i in P]) @ Op)) / 16
        if abs(c) < 1e-13: continue
        zg = compatible(P, settings); sign = (-1.0) ** (BITS @ (np.array(P) > 0))
        if not zg: raise ValueError(f"Pauli term {P} is not covered by the settings")
        for s in zg: A[s] += c * sign / len(zg)
    return A


def tomography(settings):
    """C[s, o, :, :] with rho = sum f_s[o] C[s, o]."""
    C = np.zeros((len(settings), 16, 16, 16), complex)
    for P in itertools.product(range(4), repeat=4):
        zg = compatible(P, settings); M = kron(*[PAU[i] for i in P]) / 16; sign = (-1.0) ** (BITS @ (np.array(P) > 0))
        for s in zg: C[s] += sign[:, None, None] * M[None] / len(zg)
    return C


def icosahedral_group():
    def rot(ax, th):
        ax = ax / np.linalg.norm(ax); Kx = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx
    G = [np.eye(3)]; gen = [rot(V[0], 2 * np.pi / 5), rot(V[2], 2 * np.pi / 5)]
    while True:
        new = []
        for g in G:
            for h in gen:
                x = g @ h
                if not any(np.allclose(x, y) for y in G + new): new.append(x)
        if not new: break
        G += new
    assert len(G) == 60
    U = []
    for R in G:                                                       # D'(g): the rotation that completes D(g) to a symmetry of P_K
        pi = [int(np.argmax(np.abs(V @ (R @ V[k])))) for k in range(6)]; X = np.array([V[SIGMA[k]] for k in range(6)]); Rp = None
        for s in itertools.product([1, -1], repeat=6):
            Y = np.array([s[k] * V[SIGMA[pi[k]]] for k in range(6)]); Cm = np.linalg.lstsq(X, Y, rcond=None)[0].T
            if np.allclose(Cm @ Cm.T, np.eye(3), atol=1e-9) and np.allclose(X @ Cm.T, Y, atol=1e-9) and np.linalg.det(Cm) > 0: Rp = Cm; break
        assert Rp is not None; U.append(np.kron(R, Rp))
    U = np.array(U); assert max(np.abs(u @ PK @ u.T - PK).max() for u in U) < 1e-12
    return U


UG = icosahedral_group()

# ---------------------------------------------------------------- estimators
def mitigated_frequencies(K, circ, n_set, patterns):
    """g[delay, tile, setting, 16]: frequencies multiplied by the inverse product confusion matrix of the tile."""
    meas = [c for c, o in enumerate(circ) if o["kind"] == "measurement"]; cal = [c for c, o in enumerate(circ) if o["kind"] == "calibration"]
    T = K.shape[1]; cinv = np.zeros((T, 16, 16))
    for t in range(T):
        Ms = []
        for i in range(4):
            M = np.zeros((2, 2))
            for prep in (0, 1):
                ks = [k for k in cal if patterns[circ[k]["pattern_index"][t]][i] == prep]
                cnt = sum(K[k, t].astype(float) for k in ks); p1 = (cnt @ BITS[:, i]) / cnt.sum(); M[:, prep] = [1 - p1, p1]
            Ms.append(M)
        cinv[t] = np.linalg.inv(kron(*Ms))
    nd = 1 + max(circ[c]["delay_index"] for c in meas); g = np.zeros((nd, T, n_set, 16))
    for c in meas:
        o = circ[c]
        for t in range(T): g[o["delay_index"], t, o["setting_index"][t]] = cinv[t] @ (K[c, t] / K[c, t].sum())
    return g


def omega_only(K, circ, settings, patterns, A):
    gs = mitigated_frequencies(K, circ, len(settings), patterns).mean(1)
    return np.einsum("iso,so->i", gs, A[0]) / np.einsum("iso,so->i", gs, A[1])


def state_stats(gs, C):
    """gs[setting, 16] -> statistics of the projected state before and after the twirl."""
    rho = np.einsum("so,soij->ij", gs, C); rc = ENC2.T @ rho @ ENC2; pc = np.real(np.trace(rc)); rc = rc / pc
    rs = np.einsum("gij,jk,glk->il", UG, rc, UG) / len(UG); rs = (rs + rs.conj().T) / 2
    return {"omega": float(np.real(np.trace(PK @ rc))), "P_code": float(pc), "lambda": float(np.linalg.eigvalsh(pt_A(rc, 3, 3))[0]),
            "lambda_no_projection": float(np.linalg.eigvalsh(pt_A(rho, 4, 4))[0]), "min_eig_rho_c": float(np.linalg.eigvalsh(rc)[0]),
            "lambda_twirled": float(np.linalg.eigvalsh(pt_A(rs, 3, 3))[0])}, rc


def take_tiles(circ, idx):
    """Per-tile lists of the circuit records restricted to the tiles idx."""
    cb = [dict(o) for o in circ]
    for o in cb:
        for key in ("setting_index", "pattern_index"):
            if key in o: o[key] = [o[key][j] for j in idx]
    return cb


def resample(K, circ, rng, two_stage):
    Cn, T, _ = K.shape; n = K.sum(-1); P = K / n[..., None]
    idx = rng.integers(0, T, T) if two_stage else np.arange(T)
    Kb = rng.multinomial(n[:, idx].reshape(-1), P[:, idx].reshape(-1, 16)).reshape(Cn, T, 16)
    return Kb, take_tiles(circ, idx)


if __name__ == "__main__":
    B2 = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    des = json.load(open(os.path.join(DATA, "design.json"))); pat = des["calibration_patterns"]; out = {}
    # tiles listed in design.json as excluded are dropped before any estimate is formed
    excl = des.get("tiles_excluded_from_analysis", []); keep = [t for t in range(len(des["tiles_physical_qubits"])) if t not in excl]
    for s in ("stage1", "stage2"): des[s]["circuits"] = take_tiles(des[s]["circuits"], keep)
    out["tiles_analysed"] = keep; out["tiles_excluded"] = excl
    # ---- stage 1: omega versus idle delay (seven settings)
    s1 = des["stage1"]; K1 = np.load(os.path.join(DATA, f"stage1_{s1['job_id']}_counts.npz"))["K"][:, keep]; S7 = [tuple(u) for u in des["settings_stage1"]]
    A7 = (functional(PK16, S7), functional(PI_CODE, S7)); om1 = omega_only(K1, s1["circuits"], S7, pat, A7); rng = np.random.default_rng(SEED)
    b1 = np.array([omega_only(*resample(K1, s1["circuits"], rng, True), S7, pat, A7) for _ in range(1000)])
    out["stage1"] = {"job_id": s1["job_id"], "delay_us": des["delay_us"], "omega": om1.tolist(), "omega_sd_two_stage": b1.std(0, ddof=1).tolist()}
    ok = [i for i in range(len(om1)) if all(om1[: i + 1] <= des["omega_target_for_delay_choice"])]
    out["stage1"]["delay_index_for_stage2"] = max(ok) if ok else 0
    # ---- stage 2: full tomography at the chosen delay
    s2 = des["stage2"]; K2 = np.load(os.path.join(DATA, f"stage2_{s2['job_id']}_counts.npz"))["K"][:, keep]; S81 = [tuple(u) for u in des["settings_stage2"]]
    C = tomography(S81); T = K2.shape[1]; g = mitigated_frequencies(K2, s2["circuits"], 81, pat)[0]
    pt, rc = state_stats(g.mean(0), C); tiles = [state_stats(g[t], C)[0] for t in range(T)]
    a = float(np.real(np.trace(P4 @ rc))); flat = a * P4 / 4 + (1 - a) * PK / 5
    pt.update({"weight_on_range_of_rho_ico": a, "trace_distance_from_family": float(0.5 * np.abs(np.linalg.eigvalsh(rc - flat)).sum()),
               "W_realignment_witness": float(1 + 1.5 * (1 / 9 - pt["omega"]))})
    out["stage2"] = {"job_id": s2["job_id"], "point": pt, "tiles": tiles}; boot = {}
    for name, two in (("two_stage", True), ("shots", False)):
        rng = np.random.default_rng(SEED); reps = []; reps_t = []
        for _ in range(B2):
            Kb, cb = resample(K2, s2["circuits"], rng, two); gb = mitigated_frequencies(Kb, cb, 81, pat)[0]; reps.append(state_stats(gb.mean(0), C)[0])
            if not two: reps_t.append([[state_stats(gb[t], C)[0][q] for q in ("omega", "lambda", "lambda_twirled")] for t in range(T)])
        boot[name] = {q: np.array([r[q] for r in reps]) for q in ("omega", "lambda", "lambda_twirled")}
        sd = {q: float(v.std(ddof=1)) for q, v in boot[name].items()}
        out["stage2"][name] = {"B": B2, "sd": sd, "z_entanglement": (1 / 9 - pt["omega"]) / sd["omega"], "z_PPT_prepared": pt["lambda"] / sd["lambda"],
                               "z_PPT_twirled": pt["lambda_twirled"] / sd["lambda_twirled"],
                               "fraction_replicas_lambda_twirled_le_0": float(np.mean(boot[name]["lambda_twirled"] <= 0))}
        if not two: tile_sd = np.array(reps_t).std(0, ddof=1)             # (tile, 3): omega, lambda, lambda_twirled
    json.dump(out, open(os.path.join(DATA, "analysis.json"), "w"), indent=1)
    os.makedirs(FIGDATA, exist_ok=True)
    np.savez(os.path.join(FIGDATA, "fig3.npz"), delay=np.array(des["delay_us"]), om1=om1, sd1=b1.std(0, ddof=1),
             omega=pt["omega"], lam=pt["lambda"], lam_tw=pt["lambda_twirled"], om_t=np.array([x["omega"] for x in tiles]),
             lam_t=np.array([x["lambda"] for x in tiles]), lam_tw_t=np.array([x["lambda_twirled"] for x in tiles]), tile_sd=tile_sd,
             b_om=boot["two_stage"]["omega"], b_lam=boot["two_stage"]["lambda"], b_lam_tw=boot["two_stage"]["lambda_twirled"])
    print(json.dumps({k: v for k, v in out["stage2"].items() if k != "tiles"}, indent=1)); print("stage 1 omega:", np.round(om1, 4).tolist())
