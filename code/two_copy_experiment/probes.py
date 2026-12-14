"""Probes and reference states (fixed in advance, before any data). -> data/probes.json (tracked in git, hashed in plan).\n\nState: rho_ico = Pi_range/4 (rank 4, spectrum 4 x 1/4), ensemble of 4 orthonormal Schmidt-rank-2 members V[:, i]\n(single_copy_experiment/data/ensemble4.npz, the members of the BE experiment, rho = (1/4) sum_i |v_i><v_i|).\n\nProbes (index 3a + b, A first):\n  P0 = (a*, b*): minimiser of <ab|(I - P_range)|ab> = F(a,b) for rho_ico (alternating minimisation, 200 starts, seed 0,\n       same routine as gap_F_wykonalnosc/multicopy_F.py); F(a*, b*) = 1/9.\n  P1 = interpolation between P0 and the UPB product vector u = |v_0>|v_sigma(0)> (F(u) = 1):\n       a(t) ~ cos t a* + sin t u_A, b(t) ~ cos t b* + sin t u_B, t fixed by bisection so that F(a(t), b(t)) = 1/2.\n       Control probe: the protocol must track F(a,b) away from the minimum.\nReferences per probe (same circuit skeleton as the members: Schmidt rank 2, Schmidt values s0, s1 of the members,\ns0^2 = 5/6, s1^2 = 1/6 to 1e-6; local orthonormal bases {a, a', a''}, {b, b', b''} completed deterministically):\n  chi1 = s0|a b> + s1|a' b'>,  chi2 = s1|a b> - s0|a' b'>,  chi3 = s0|a' b''> + s1|a'' b'>.\n  1 copy:  |<ab|chi1>|^2 = 5/6, |<ab|chi2>|^2 = 1/6, |<ab|chi3>|^2 = 0.\n  2 copies (copy 1, copy 2): (chi1,chi1) -> 5/6, (chi2,chi2) -> 1/6, (chi3,chi3) -> 0, every mixed pair -> 0\n  (chi1, chi2, chi3 are mutually orthogonal)\n  (ideal value of the 2-copy estimator = Re <ab|x><x|y><y|ab> for pure copies x, y).\nTheir values do not depend on rho_ico: the calibration does not use any knowledge of the state under test."""
import json, sys
import numpy as np
from common import DANE, LUKA, MUX, atomic_json, log_to, LOGI

sys.path.append(str(LUKA))
from common_F import F_numeric, ikosaedr  # noqa: E402

log = log_to(LOGI / "probes.log")


def complete_basis(v):
    """Deterministic orthonormal completion: columns (v, v', v'') with v' and v'' from QR of [v, e0, e1, e2]."""
    M = np.column_stack([v, np.eye(3, dtype=complex)])
    Q, _ = np.linalg.qr(M)
    Q = Q[:, :3]
    ph = np.vdot(Q[:, 0], v)
    Q[:, 0] *= ph / abs(ph)
    assert np.allclose(Q[:, 0], v, atol=1e-12) and np.allclose(Q.conj().T @ Q, np.eye(3), atol=1e-12)
    return Q


def Fab(K, a, b):
    v = np.kron(a, b)
    return float(np.real(v.conj() @ K @ v))


def references(a, b, s0, s1):
    A, B = complete_basis(a), complete_basis(b)
    k = lambda i, j: np.kron(A[:, i], B[:, j])
    chi = {"chi1": s0 * k(0, 0) + s1 * k(1, 1), "chi2": s1 * k(0, 0) - s0 * k(1, 1), "chi3": s0 * k(1, 2) + s1 * k(2, 1)}
    for v in chi.values():
        assert abs(np.linalg.norm(v) - 1) < 1e-12
        assert np.linalg.svd(v.reshape(3, 3), compute_uv=False)[2] < 1e-12
    return chi


def main():
    r = ikosaedr()
    zes = np.load(MUX / "data" / "ensemble4.npz")
    V, rho = zes["V"], zes["rho"]
    assert np.abs(r - rho).max() < 1e-12, "rho_ico from ikosaedr() != ensemble4.npz"
    K = np.eye(9) - 4 * r                      # I - P_range
    F0, (a0, b0) = F_numeric(K, starts=200, return_vec=True)
    assert abs(F0 - 1 / 9) < 1e-9, F0
    # UPB vector with F = 1 (kernel of rho_ico is spanned by the 5 UPB product vectors)
    phi = (1 + np.sqrt(5)) / 2
    Vt = [np.array(v, float) / np.linalg.norm(v) for v in [(0, 1, phi), (0, -1, phi), (1, phi, 0), (-1, phi, 0), (phi, 0, 1), (phi, 0, -1)]]
    sig = (0, 1, 4, 5, 3, 2)
    best = max(range(6), key=lambda i: Fab(K, Vt[i].astype(complex), Vt[sig[i]].astype(complex)))
    uA, uB = Vt[best].astype(complex), Vt[sig[best]].astype(complex)
    assert abs(Fab(K, uA, uB) - 1) < 1e-12

    def ab(t):
        a = np.cos(t) * a0 + np.sin(t) * uA; b = np.cos(t) * b0 + np.sin(t) * uB
        return a / np.linalg.norm(a), b / np.linalg.norm(b)
    ts = np.linspace(0, np.pi / 2, 2001)
    Fs = np.array([Fab(K, *ab(t)) for t in ts])
    i1 = int(np.argmax(Fs >= 0.5))
    lo, hi = ts[i1 - 1], ts[i1]
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if Fab(K, *ab(mid)) < 0.5 else (lo, mid)
    a1, b1 = ab((lo + hi) / 2)
    F1 = Fab(K, a1, b1)
    assert abs(F1 - 0.5) < 1e-12, F1
    s = zes["schmidt"][:, :2]
    s0, s1 = float(np.sqrt(5 / 6)), float(np.sqrt(1 / 6))
    assert np.abs(s[[0, 2]] - [s0, s1]).max() < 1e-4, s
    out = dict(stan="rho_ico = Pi_range/4", schmidt_ref=[s0, s1], members_schmidt=s.tolist(), probes={})
    for name, (a, b) in (("P0", (a0, b0)), ("P1", (a1, b1))):
        pr = np.kron(a, b)
        p_i = [float(abs(np.vdot(V[:, i], pr)) ** 2) for i in range(4)]
        m1 = float(np.real(pr.conj() @ r @ pr)); m2 = float(np.real(pr.conj() @ r @ r @ pr))
        F = Fab(K, a, b)
        chi = references(a, b, s0, s1)
        ref1 = {k: float(abs(np.vdot(pr, v)) ** 2) for k, v in chi.items()}
        val2 = lambda x, y: float(np.real(np.vdot(pr, x) * np.vdot(x, y) * np.vdot(y, pr)))
        ref2 = {f"{x},{y}": val2(chi[x], chi[y]) for x in chi for y in chi}
        pop2 = {f"{x},{y}": (ref1[x] + ref1[y]) / 2 for x in chi for y in chi}      # ideal P(copy 1 = ab)
        mem2 = [[val2(V[:, i].astype(complex), V[:, j].astype(complex)) for j in range(4)] for i in range(4)]
        assert abs(np.mean(mem2) - m2) < 1e-12 and abs(np.mean(p_i) - m1) < 1e-12
        assert abs((1 - m1 ** 2 / m2) - F) < 1e-10
        out["probes"][name] = dict(a=[[x.real, x.imag] for x in a], b=[[x.real, x.imag] for x in b], F=F, m1=m1, m2=m2,
                                   p_members=p_i, m2_pairs=mem2,
                                   chi={k: [[x.real, x.imag] for x in v] for k, v in chi.items()},
                                   ref1=ref1, ref2=ref2, pop2=pop2)
        log(f"{name}: F = {F:.6f}, m1 = {m1:.6f}, m2 = {m2:.6f}, p_i = {np.round(p_i, 4).tolist()}, "
            f"ref1 = {ref1}, ref2 = {ref2}")
    out["P1_t"] = float((lo + hi) / 2); out["upb_index"] = int(best)
    atomic_json(DANE / "probes.json", out)
    log("->", DANE / "probes.json")


def load():
    d = json.load(open(DANE / "probes.json"))
    c = lambda L: np.array([x[0] + 1j * x[1] for x in L])
    for p in d["probes"].values():
        p["a"], p["b"] = c(p["a"]), c(p["b"])
        p["chi"] = {k: c(v) for k, v in p["chi"].items()}
    return d


if __name__ == "__main__":
    main()
