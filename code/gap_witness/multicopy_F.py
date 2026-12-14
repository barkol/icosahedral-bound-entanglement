"""Vandermonde protocol (article, eq. augmented): m_k(a,b) = Tr[rho^k |ab><ab|] tested with Hadamard with controlled
cyclic shift of k copies (k - 1 controlled register swaps = 4(k - 1) Fredkin gates) and measurement of the shot
|ab><ab| on copy 1 (instead of separate probe register; estimator X = Z_anc * 1[copy1 = ab], E X = Re Tr[O C rho^(x)k] = m_k).
k = 1: no ancilla, P(ab) on one copy. Encoding 3x3 on 2 + 2 qubits (as in experiment).
For k = 1..4 and backends ibm_aachen (snapshot 03.10) / ibm_kingston (snapshot 02.10), only target readout:
  qubits, CZ and depth 2q after transpilation (opt. 3, best of 4 seeds), circuit time,
  f_k = (noisy value)/(ideal) from Aer simulation (noise model from target, T1/T2 in idle windows, readout)
  on tuple 'same tuple member 0, probe (a*, b*) = gap minimizer rho_ico'.
Synthetic control before noise: noise-free simulation reproduces m_k tuples (|<ab|psi>|^2) within 4 sd.
Checkpoint after each (backend, k) -> data/multicopy_F.json (resume; --force)."""
import sys, json, time
import numpy as np
from common_F import *

sys.path.insert(0, str(FEAS)); sys.path.insert(1, str(MUX))
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import UnitaryGate
from target_backend import load_target, SnapBackend, run_noisy
import circuits as O

OUT = DANE / "multicopy_F.json"
log = log_to(LOGI / "multicopy_F.log")


def unit_with_first(v):
    M = np.eye(3, dtype=complex); M[:, 0] = v
    Q, R = np.linalg.qr(M)
    Q[:, 0] *= (v @ Q[:, 0].conj()) / abs(v @ Q[:, 0].conj())  # faza: Q[:,0] = v
    assert np.allclose(Q[:, 0], v, atol=1e-10)
    return Q


def comp4(U3):
    W = np.eye(4, dtype=complex); W[:3, :3] = U3
    return W


def circuit(k, psi_list, a, b):
    """k copies (pure state members psi_list[k] (9-dim)), ancilla = qubit 0 (when k >= 2)."""
    off = 1 if k >= 2 else 0
    n = off + 4 * k
    qc = QuantumCircuit(n, 1 + 4 if k >= 2 else 4)
    for c in range(k):
        qc.compose(O.schmidt2_circuit(psi_list[c], f"p{c}"), qubits=list(range(off + 4 * c, off + 4 * c + 4)), inplace=True)
    if k >= 2:
        qc.h(0)
        for j in range(k - 1):                       # (0 1)(1 2)...: cyclic shift
            for q in range(4):
                qc.cswap(0, off + 4 * j + q, off + 4 * (j + 1) + q)
        qc.h(0)
    Ua, Ub = unit_with_first(a), unit_with_first(b)
    qc.append(UnitaryGate(comp4(Ua.conj().T)), [off + 0, off + 1])
    qc.append(UnitaryGate(comp4(Ub.conj().T)), [off + 2, off + 3])
    if k >= 2:
        qc.measure(0, 0)
        for q in range(4):
            qc.measure(off + q, 1 + q)
    else:
        for q in range(4):
            qc.measure(q, q)
    return qc


def estimator(counts, k):
    n = sum(counts.values()); s = 0.0; p_ab = 0.0
    for key, v in counts.items():
        bits = key.replace(" ", "")[::-1]           # bits[i] = clbit i
        if k >= 2:
            z = 1 - 2 * int(bits[0]); reg = bits[1:5]
        else:
            z = 1; reg = bits[0:4]
        hit = all(ch == "0" for ch in reg)
        s += v * z * hit; p_ab += v * hit
    return s / n, p_ab / n


def n2q(qc):
    return sum(1 for i in qc.data if len(i.qubits) == 2 and i.operation.name not in ("barrier",))


def d2q(qc):
    return qc.depth(lambda i: len(i.qubits) == 2 and i.operation.name != "barrier")


def duration_us(qc, t):
    from qiskit.transpiler import PassManager
    from qiskit.transpiler.passes import ALAPScheduleAnalysis
    from target_backend import durations
    pm = PassManager([ALAPScheduleAnalysis(durations(t))])
    pm.run(qc)
    st = pm.property_set["node_start_time"]
    end = 0
    for node, t0 in st.items():
        d = durations(t).get(node.op, [qc.find_bit(q).index for q in node.qargs], unit="dt") if node.op.name != "barrier" else 0
        end = max(end, t0 + (d or 0))
    return end * t.dt * 1e6


def main():
    res = json.load(open(OUT)) if OUT.exists() and "--force" not in sys.argv else {}
    r = ikosaedr()
    V = np.load(MUX / "data" / "ensemble4.npz")["V"]
    F, (a, b) = F_numeric(np.eye(9) - 4 * r, starts=200, return_vec=True)
    pr = np.kron(a, b)
    iv = int(np.argmax([abs(pr.conj() @ V[:, i]) for i in range(4)]))
    psi = V[:, iv]
    ov = float(abs(pr.conj() @ psi) ** 2)
    m1_rho = float(np.real(pr.conj() @ r @ pr))
    log(f"member {iv}; probe (a*,b*): F = {F:.6f}, |<ab|psi_0>|^2 = {ov:.4f}, <ab|rho|ab> = {m1_rho:.4f} (= (1-F)/4 = {(1-F)/4:.4f})")
    for bk in ("ibm_aachen", "ibm_kingston"):
        t = load_target(bk); B = SnapBackend(t)
        for k in (1, 2, 3, 4):
            key = f"{bk}_k{k}"
            if key in res:
                log("  cache", key); continue
            qc = circuit(k, [psi] * k, a, b)
            # synthetic control without noise (on logical circuit)
            from qiskit_aer import AerSimulator
            cid = AerSimulator(seed_simulator=1).run(transpile(qc, basis_gates=["u", "cx"]), shots=40000).result().get_counts()
            mid, pid = estimator(cid, k)
            sd = np.sqrt(max(pid - mid ** 2, 1e-12) / 40000)
            if abs(mid - ov) > 4 * sd + 1e-3:
                raise SystemExit(f"CONTROL ERROR: k = {k}, m = {mid:.4f}, expected {ov:.4f}")
            best = None; t0 = time.time()
            for sd_ in range(4):
                isa = transpile(qc, backend=B, optimization_level=3, seed_transpiler=20261004 + sd_)
                if best is None or n2q(isa) < n2q(best):
                    best = isa
            isa = best
            nq = len({isa.find_bit(q).index for ins in isa.data if ins.operation.name not in ("barrier", "delay") for q in ins.qubits})
            dur = duration_us(isa, t)
            log(f"  {key}: logical qubits {qc.num_qubits}, active physical {nq}, CZ {n2q(isa)}, depth 2q {d2q(isa)}, "
                f"time {dur:.2f} us [transp. {time.time()-t0:.0f} s]")
            shots = 40000 if k <= 2 else (20000 if k == 3 else 6000)
            t0 = time.time()
            meth = "density_matrix" if nq <= 13 else "statevector"
            cn, act = run_noisy(isa, t, shots, seed=5, method=meth)
            mn, pn = estimator(cn, k)
            sdn = np.sqrt(max(pn - mn ** 2, 1e-12) / shots)
            fk = mn / ov
            res[key] = dict(k=k, kopie=k, kubity_log=qc.num_qubits, kubity_fiz=nq, cz=n2q(isa), d2q=d2q(isa), czas_us=dur,
                            m_ideal=ov, m_noisy=mn, sd=sdn, f=fk, f_sd=sdn / ov, P_ab_noisy=pn, shots=shots, metoda=meth,
                            sym_s=time.time() - t0)
            log(f"    Aer: m = {mn:.4f} +- {sdn:.4f} (idealnie {ov:.4f}) -> f_{k} = {fk:.3f} +- {sdn/ov:.3f}; "
                f"P(ab) = {pn:.3f} [{time.time()-t0:.0f} s, {meth}]")
            res["sonda"] = dict(F=F, a=[[x.real, x.imag] for x in a], b=[[x.real, x.imag] for x in b], m1_rho=m1_rho, overlap_psi0=ov)
            atomic_json(OUT, res)
    log("->", OUT)


if __name__ == "__main__":
    main()
