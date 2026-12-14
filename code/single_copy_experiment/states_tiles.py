"""Density after noise (Aer model with Aachen target, each tile with its own errors) for 13 sites on each tile
from data/tiles.json (sum of sets for all N). Members: ISA perimeter (opt. 3, tile layout) -> cel_backend.noisy_dm
(depolarization from gate errors, T1/T2 on gates and in ALAP windows). Code states: X with depolarization 2 e_x.
Reading NOT counted here (separately, from 'measure' tile errors). Qubit order: logical.
Inter-tile listening omitted (assumption). Result: data/rho_tiles/<a1>_<a0>_<b0>_<b1>.npz (checkpoint per tile)."""
import json, sys
import multiprocessing as mp
import numpy as np
from common import DANE, atomic_npz, load_target_snapshot, log_to, LOGI

OUT = DANE / "rho_tiles"
OUT.mkdir(exist_ok=True)


def logical_dm(rho, act, lay):
    n = len(act)
    assert n == 4, ("active qubits", act)
    loc = [act.index(p) for p in lay]
    T = rho.reshape([2] * 8)
    ax = [n - 1 - loc[i] for i in reversed(range(4))]
    T = T.transpose(ax + [a + n for a in ax])
    return T.reshape(16, 16)


def one_tile(args):
    tile, tpath = args
    import pickle
    from target_backend import SnapBackend, noisy_dm
    import circuits as O
    f = OUT / ("_".join(map(str, tile)) + ".npz")
    if f.exists():
        return str(f)
    t = pickle.load(open(tpath, "rb"))
    bk = SnapBackend(t)
    V = np.load(DANE / "ensemble4.npz")["V"]
    lay = O.tile_layout(tile)
    rhos, cz, fid = [], [], []
    for st in range(O.N_STATES):
        v = O.ideal_vector(st, V)
        if st < 4:
            ins, _ = O.prep_isa(st, tile, bk, V)
            from qiskit import QuantumCircuit
            qc = QuantumCircuit(t.num_qubits)
            for op, qs in ins:
                qc.append(op, qs)
            rho, act = noisy_dm(qc, t)
            r = logical_dm(np.asarray(rho), act, lay)
            cz.append(O.n2q(ins))
        else:
            x = O.CODE9[st - 4]
            r = np.outer(v, v.conj())
            for k in range(4):           # depolarization after X gate (or no gate)
                if (x >> k) & 1:
                    e = 2 * t["x"][(lay[k],)].error
                    r = depol1(r, k, e)
            cz.append(0)
        rhos.append(r); fid.append(float(np.real(v.conj() @ r @ v)))
    ro = np.array([t["measure"][(q,)].error for q in lay])
    atomic_npz(f, tile=np.array(tile), rhos=np.array(rhos), cz=np.array(cz), fid=np.array(fid), ro=ro)
    return str(f)


def depol1(r, k, p):
    X = np.array([[0, 1], [1, 0]]); Y = np.array([[0, -1j], [1j, 0]]); Z = np.diag([1., -1.])
    out = (1 - p) * r
    for P in (X, Y, Z):
        M = np.array([[1.]])
        for q in reversed(range(4)):
            M = np.kron(M, P if q == k else np.eye(2))
        out = out + p / 3 * M @ r @ M.conj().T
    return out


def tiles_all():
    K = json.load(open(DANE / "tiles.json"))
    s = set()
    for w in K["wybory"].values():
        s |= {tuple(x) for x in w["kafelki"]}
    return sorted(s)


def load_all(tiles):
    out = {}
    for tile in tiles:
        d = np.load(OUT / ("_".join(map(str, tile)) + ".npz"))
        out[tuple(tile)] = dict(rhos=d["rhos"], ro=d["ro"], fid=d["fid"], cz=d["cz"])
    return out


if __name__ == "__main__":
    log = log_to(LOGI / "states_tiles.log")
    t, tp = load_target_snapshot(sys.argv[1] if len(sys.argv) > 1 else None)
    tiles = tiles_all()
    log(f"tiles to count: {len(tiles)} (snapshot {tp.name})")
    with mp.get_context("fork").Pool(min(14, len(tiles))) as pool:
        for i, f in enumerate(pool.imap_unordered(one_tile, [(tl, str(tp)) for tl in tiles])):
            log(f"  [{i + 1}/{len(tiles)}] {f.split('/')[-1]}")
    D = load_all(tiles)
    for tile in tiles:
        d = D[tuple(tile)]
        log(tile, "CZ", d["cz"][:4].tolist(), "F of the members", np.round(d["fid"][:4], 4).tolist(), "odczyt", np.round(d["ro"], 4).tolist())
