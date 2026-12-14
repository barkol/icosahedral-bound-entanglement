"""NULL target of the control experiment (fixed before any data of this control). -> data/ensemble_null.npz,
data/probes.json (same format as two_copy_experiment/data/probes.json, probe P0 only).

Requirement: the same protocol, circuit skeleton and calibration as for rho_ico, but a state whose range is spanned by
product vectors, so that F(rho) = 0 and F(a, b) = 0 at the probe.

Construction (all deterministic, all REAL like rho_ico, its members and its probe, so that the 2-qubit syntheses
fall into the same gate classes and the circuits have the same CZ counts):
  * probe P0 = (a*, b*) = EXACTLY the probe of the rho_ico job (two_copy_experiment/data/probes.json). Hence the
    probe rotation, the whole core (H, 4 x CSWAP, H, probe rotation) and the three reference states chi1..chi3 (built
    from (a*, b*) and s0, s1 only) are IDENTICAL to the rho_ico job. Only the 4 ensemble members differ.
  * range R = span{a*, a'} (x) span{b*, b'} with a' = cos(t) e1 + sin(t) e2, (e1, e2) = completion of a* (complete_basis),
    (t_A, t_B) = the angles chosen by choice_angles.py (data/angles.json: noise-model rule, smallest modelled bias of F0);
    without data/angles.json the first rule is used (t on a grid of 3600 angles minimising the largest component weight
    of a', same for b'), which is also how choice_angles.py obtains the local frame W. dim R = 4 = dim range(rho_ico); R is spanned by the 4 product vectors {a*, a'} x {b*, b'}, so
    rho0 = Pi_R/4 = (Pi_A/2) (x) (Pi_B/2) is SEPARABLE (a product state) with the same equal spectrum (4 x 1/4) as rho_ico:
    the estimator's equal-spectrum promise holds exactly and F(rho0) = 0, F(a*, b*) = <a*b*|(I - P_R)|a*b*> = 0.
  * members: a real orthonormal basis w_i of R (W in O(4), local frame (a*, a') x (b*, b')) with
      - Schmidt values of w_i = Schmidt values of the rho_ico member i (0.9129/0.4082, 0.9078/0.4195; achieved to 1e-5):
        every member is ENTANGLED (Schmidt rank 2) and is prepared by the same schmidt2_circuit skeleton;
      - |<a*b*|w_i>|^2 = q_i = (9/8) p_i(rho_ico) (to 1e-7): the probe overlaps reproduce the profile of the rho_ico run
        (0.509, 0.091, 0.013, 0.276) rescaled to sum 1, so the 16 member pairs have the same relative weights.
    (6 parameters of SO(4), 7 conditions: least squares, 300 seeded starts, both det signs; best kept.)
  * ideal values: m1 = 1/4, m2 = 1/16 -> F = 1 - m1^2/m2 = 0 (rho_ico: 2/9, 1/18 -> 1/9; the same derivatives
    dF/dm1 = -2 m1/m2 = -8, dF/dm2 = m1^2/m2^2 = 16, i.e. the same error propagation). F_numeric (routine of the
    rho_ico run, 200 starts) confirms min F(rho0) = 0.
"""
import json, sys
import numpy as np
from scipy.linalg import expm
from scipy.optimize import least_squares
from common import DANE, LUKA, PROTF, atomic_json, log_to, LOGI

sys.path.append(str(LUKA))
from common_F import F_numeric  # noqa: E402

log = log_to(LOGI / "target_null.log")
S0, S1 = float(np.sqrt(5 / 6)), float(np.sqrt(1 / 6))


def complete_basis(v):
    """Identical to two_copy_experiment/probes.complete_basis."""
    M = np.column_stack([v, np.eye(3, dtype=complex)])
    Q, _ = np.linalg.qr(M)
    Q = Q[:, :3]
    ph = np.vdot(Q[:, 0], v)
    Q[:, 0] *= ph / abs(ph)
    assert np.allclose(Q[:, 0], v, atol=1e-12) and np.allclose(Q.conj().T @ Q, np.eye(3), atol=1e-12)
    return Q


def references(a, b, s0, s1):
    """Identical to two_copy_experiment/probes.references."""
    A, B = complete_basis(a), complete_basis(b)
    k = lambda i, j: np.kron(A[:, i], B[:, j])
    chi = {"chi1": s0 * k(0, 0) + s1 * k(1, 1), "chi2": s1 * k(0, 0) - s0 * k(1, 1), "chi3": s0 * k(1, 2) + s1 * k(2, 1)}
    for v in chi.values():
        assert abs(np.linalg.norm(v) - 1) < 1e-12
        assert np.linalg.svd(v.reshape(3, 3), compute_uv=False)[2] < 1e-12
    return chi


def asym(x):
    A = np.zeros((4, 4))
    A[np.triu_indices(4, 1)] = x
    return A - A.T


def solve_W(q, sv, starts=300, seed=1):
    """Real orthogonal W (columns = members in R^2 (x) R^2, index 2i + j) with W[0, i]^2 = q_i, Schmidt s0 = sv[i]."""
    def mk(x, refl):
        W = expm(asym(x))
        return W @ np.diag([1, 1, 1, -1.0]) if refl else W

    def res(x, refl):
        W = mk(x, refl)
        return np.array([W[0, i] ** 2 - q[i] for i in range(4)] +
                        [np.linalg.svd(W[:, i].reshape(2, 2), compute_uv=False)[0] - sv[i] for i in range(4)])
    rng = np.random.default_rng(seed)
    best = None
    for refl in (0, 1):
        for _ in range(starts):
            sol = least_squares(res, rng.standard_normal(6) * 2, args=(refl,), xtol=1e-15, ftol=1e-15, gtol=1e-15)
            c = float(np.abs(res(sol.x, refl)).max())
            if best is None or c < best[0] - 1e-12:
                best = (c, sol.x, refl)
    c, x, refl = best
    assert c < 1e-4, f"no solution W (residual {c:.1e})"
    return mk(x, refl), c, res(x, refl)


def spread_complement(v):
    """Unit vector a' perpendicular to v (real), minimising its largest component weight (grid of 3600 angles)."""
    E = complete_basis(v.astype(complex)).real[:, 1:]
    ts = np.arange(3600) * np.pi / 3600
    cand = [np.cos(t) * E[:, 0] + np.sin(t) * E[:, 1] for t in ts]
    k = int(np.argmin([np.max(c ** 2) for c in cand]))
    return cand[k], float(ts[k])


def main():
    ico = json.load(open(PROTF / "data" / "probes.json"))
    p_ico = np.array(ico["probes"]["P0"]["p_members"])
    sv = [tuple(s) for s in ico["members_schmidt"]]           # Schmidt values of the rho_ico members, per member
    q = p_ico / p_ico.sum()
    assert abs(p_ico.sum() - 8 / 9) < 1e-9
    a = np.array([x[0] for x in ico["probes"]["P0"]["a"]]); b = np.array([x[0] for x in ico["probes"]["P0"]["b"]])
    assert max(abs(x[1]) for x in ico["probes"]["P0"]["a"] + ico["probes"]["P0"]["b"]) == 0
    W, c, rr = solve_W(q, [s_[0] for s_ in sv])
    log(f"W in O(4): residuum max {c:.1e} (warunki |<ab|w_i>|^2: {np.abs(rr[:4]).max():.1e}, s0: {np.abs(rr[4:]).max():.1e}); "
        f"q = {np.round(q, 6).tolist()}")
    ap_, tA = spread_complement(a); bp_, tB = spread_complement(b)
    katy_r1 = [tA, tB]
    if (DANE / "angles.json").exists():                       # angles chosen by choice_angles.py (noise-model rule)
        w = json.load(open(DANE / "angles.json"))["wybor"]
        tA, tB = float(w["tA"]), float(w["tB"])
        EA = complete_basis(a.astype(complex)).real[:, 1:]; EB = complete_basis(b.astype(complex)).real[:, 1:]
        ap_ = np.cos(tA) * EA[:, 0] + np.sin(tA) * EA[:, 1]; bp_ = np.cos(tB) * EB[:, 0] + np.sin(tB) * EB[:, 1]
        log(f"angles from data/angles.json (choice_angles.py): tA {tA:.4f}, tB {tB:.4f} (rule 1: {katy_r1[0]:.4f}, {katy_r1[1]:.4f})")
    JA = np.column_stack([a, ap_]); JB = np.column_stack([b, bp_])
    J = np.kron(JA, JB)                                       # C^4 (index 2i + j) -> C^9 (index 3a + b)
    V = J @ W
    rho = V @ V.conj().T / 4
    PR_ = J @ J.conj().T
    a, b = a.astype(complex), b.astype(complex)
    pr = np.kron(a, b)
    K = np.eye(9) - 4 * rho
    # ---- checks
    assert np.allclose(V.conj().T @ V, np.eye(4), atol=1e-12), "non-orthogonal members"
    assert np.allclose(4 * rho, PR_, atol=1e-12), "rho != Pi_R/4"
    prod = np.array([np.kron(JA[:, i], JB[:, j]) for i in range(2) for j in range(2)]).T
    assert np.abs(np.imag(V)).max() == 0 and np.linalg.matrix_rank(prod, tol=1e-10) == 4 and np.allclose(PR_ @ prod, prod, atol=1e-12)
    schm = [np.linalg.svd(V[:, i].reshape(3, 3), compute_uv=False) for i in range(4)]
    for i, s in enumerate(schm):
        assert s[2] < 1e-12 and np.allclose(s[:2], sv[i], atol=1e-4), (i, s)
    Fab = float(np.real(pr.conj() @ K @ pr))
    assert abs(Fab) < 1e-12, Fab
    Fmin, (a_n, b_n) = F_numeric(K, starts=200, return_vec=True)
    assert abs(Fmin) < 1e-10, Fmin
    p_i = np.array([abs(np.vdot(V[:, i], pr)) ** 2 for i in range(4)])
    assert np.allclose(p_i, q, atol=1e-6)
    m1 = float(np.real(pr.conj() @ rho @ pr)); m2 = float(np.real(pr.conj() @ rho @ rho @ pr))
    assert abs(m1 - 0.25) < 1e-12 and abs(m2 - 1 / 16) < 1e-12 and abs(1 - m1 ** 2 / m2) < 1e-12
    # partial transpose: rho0 is a product state (Pi_A/2 (x) Pi_B/2) -> separable
    PA, PB = JA @ JA.conj().T, JB @ JB.conj().T
    assert np.allclose(rho, np.kron(PA / 2, PB / 2), atol=1e-12)
    chi = references(a, b, S0, S1)
    ref1 = {k_: float(abs(np.vdot(pr, v)) ** 2) for k_, v in chi.items()}
    val2 = lambda x, y: float(np.real(np.vdot(pr, x) * np.vdot(x, y) * np.vdot(y, pr)))
    ref2 = {f"{x},{y}": val2(chi[x], chi[y]) for x in chi for y in chi}
    pop2 = {f"{x},{y}": (ref1[x] + ref1[y]) / 2 for x in chi for y in chi}
    mem2 = [[val2(V[:, i], V[:, j]) for j in range(4)] for i in range(4)]
    assert abs(np.mean(mem2) - m2) < 1e-12 and abs(np.mean(p_i) - m1) < 1e-12
    wmax = dict(a=float(np.abs(a).max() ** 2), b=float(np.abs(b).max() ** 2),
                czlony_9=float(max(np.abs(V[:, i]).max() ** 2 for i in range(4))))
    ico_chi = {k_: np.array([x[0] + 1j * x[1] for x in v]) for k_, v in ico["probes"]["P0"]["chi"].items()}
    dchi = max(float(np.abs(chi[k_] - ico_chi[k_]).max()) for k_ in chi)
    assert dchi < 1e-14, dchi
    log(f"probe and references chi1..chi3 identical to rho_ico task (max |d chi| = {dchi:.1e}); a' angle {tA:.4f}, "
        f"b' angle {tB:.4f}")
    log(f"max computational component weight: probe a {wmax['a']:.3f}, b {wmax['b']:.3f}, "
        f"member {wmax['czlony_9']:.3f}")
    log(f"rho0 = Pi_R/4 = (Pi_A/2) (x) (Pi_B/2), R = span(a*,a') (x) span(b*,b') (distributed by 4 products): F(rho0) = 0; "
        f"F_numeric (200 starts) = {Fmin:.1e}")
    log(f"P0: F = {Fab:.1e}, m1 = {m1:.6f}, m2 = {m2:.6f}, p_i = {np.round(p_i, 4).tolist()} (rho_ico: "
        f"{np.round(p_ico, 4).tolist()}), Schmidt members = {[np.round(s[:2], 4).tolist() for s in schm]}; ref1 {ref1}")
    c2 = lambda L: [[x.real, x.imag] for x in L]
    out = dict(stan="rho0 = Pi_R/4, R = span{a*, a'} (x) span{b*, b'} (separable, product state), F = 0",
               schmidt_ref=[S0, S1], members_schmidt=[s[:2].tolist() for s in schm], katy_dopelnien=[tA, tB], katy_regula1=katy_r1,
               JA=JA.real.tolist(), JB=JB.real.tolist(),
               probes={"P0": dict(a=c2(a), b=c2(b), F=Fab, m1=m1, m2=m2, p_members=p_i.tolist(), m2_pairs=mem2,
                                  chi={k_: c2(v) for k_, v in chi.items()}, ref1=ref1, ref2=ref2, pop2=pop2)},
               F_numeric_min=Fmin, wagi_max=wmax, p_ico=p_ico.tolist())
    atomic_json(DANE / "probes.json", out)
    np.savez(DANE / "ensemble_null.npz", V=V, rho=rho, W=W, JA=JA, JB=JB, schmidt=np.array([s for s in schm]))
    log("->", DANE / "probes.json", DANE / "ensemble_null.npz")


if __name__ == "__main__":
    main()
