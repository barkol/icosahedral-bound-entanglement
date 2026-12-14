"""Audit: integrality. (1) circuits sent to IBM == plan.qpy (instruction by instruction), (2) IBM bits == local bits,
(3) K authors == K from bits (my count), (4) other tasks on account 01-03.10 (drawer)."""
import os  # needed by the relative paths below
import json, io, hashlib, numpy as np
from qiskit import qpy
SRC = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../single_copy_experiment")) + "/"
plan = json.load(open(SRC + "plan/plan.json"))
raw = open(SRC + "plan/plan.qpy", "rb").read()
print("qpy sha256 matching plan.json:", hashlib.sha256(raw).hexdigest() == plan["qpy_sha256"])
pc = qpy.load(io.BytesIO(raw)); ic = qpy.load(open("data/ibm_inputs.qpy", "rb"))
def sig(c):
    return [(i.operation.name, tuple(c.find_bit(q).index for q in i.qubits), tuple(c.find_bit(x).index for x in i.clbits),
             tuple(round(float(p), 12) for p in i.operation.params)) for i in c.data]
same = all(a.name == b.name and sig(a) == sig(b) for a, b in zip(pc, ic)) and len(pc) == len(ic)
print("IBM circuits == plan.qpy:", same, len(pc), len(ic))
print("nazwy w kolejnosci planu:", [c.name for c in ic] == plan["names"])
bi = np.load("data/ibm_bits_audit.npz"); bl = np.load(SRC + "results/db0cks6p9f3c73dakfeg_bits.npz")
print("IBM bits == local:", all(np.array_equal(bi[k], bl[k]) for k in bi.files), len(bi.files))
K = np.load(SRC + "results/db0cks6p9f3c73dakfeg.npz")["K"]
N = plan["N"]
Km = np.zeros_like(K)
for c in range(len(pc)):
    a = bi[f"c{c:03d}"]                                   # (shots, 12) big-endian bajty; bit j = clbit j
    bits = np.unpackbits(a, axis=1)[:, ::-1][:, :4 * N]   # column j = clbit j
    for t in range(N):
        x = (bits[:, 4 * t:4 * t + 4] * (1 << np.arange(4))).sum(1)
        Km[c, t] = np.bincount(x, minlength=16)
print("K authors == K from bits (my):", np.array_equal(K, Km))
# test bit direction: calibration circuits should produce pattern
d = plan["design"]
for c, ci in enumerate(d["circuits"]):
    if ci["kind"] == "kal":
        ok = []
        for t, sl in enumerate(ci["tiles"]):
            x = sum(int(b) << k for k, b in enumerate(sl[1]))
            ok.append(Km[c, t, x] / Km[c, t].sum())
        print(f"  kal circuit {c}: P(pattern) min {min(ok):.4f} avg {np.mean(ok):.4f}")
np.save("data/K_from_bits.npy", Km)
# tasks on account
from qiskit_ibm_runtime import QiskitRuntimeService
import datetime as dt
svc = QiskitRuntimeService(name="ibm-account")
jobs = svc.jobs(limit=50, created_after=dt.datetime(2026, 9, 25))
for j in jobs:
    try:
        print("  task", j.job_id(), j.creation_date, j.backend().name, str(j.status()), j.tags, (j.metrics().get("usage") or {}).get("quantum_seconds"))
    except Exception as e:
        print("  task", j.job_id(), repr(e))
