"""Check that the archived transpiled circuits are the ones run on ibm_kingston on 13 December 2026.

Unpacks data/hardware_ibm_kingston_twirl/circuits_qpy_20261213.tar.gz to a temporary directory and compares
the SHA-256 of every QPY file with the field transpiled_circuits_sha256 of its job in design.json; then loads
the circuits with qiskit and compares their number with the first axis of the counts K in stage*_counts.npz.
Usage: python code/twirl_experiment/check_circuits.py   (about 1 min; needs qiskit >= 2.4)
"""
import hashlib, json, sys, tarfile, tempfile
from pathlib import Path
import numpy as np
from qiskit import qpy

D = Path(__file__).resolve().parents[2] / "data" / "hardware_ibm_kingston_twirl"
design = json.loads((D / "design.json").read_text())
bad = 0
with tempfile.TemporaryDirectory() as tmp:
    with tarfile.open(D / "circuits_qpy_20261213.tar.gz") as tar:
        tar.extractall(tmp, filter="data")
    plan = json.loads((Path(tmp) / "plan" / "plan.json").read_text())
    if plan["plan_hash"] != design["plan_sha256"]:
        print("plan hash differs from design.json"); bad += 1
    for name, job in design["jobs"].items():
        f = Path(tmp) / "plan" / f"{name}.qpy"
        h = hashlib.sha256(f.read_bytes()).hexdigest()
        with open(f, "rb") as fh:
            n = len(qpy.load(fh))
        K = np.load(D / job["counts_file"])["K"]
        ok = h == job["transpiled_circuits_sha256"] and n == job["n_circuits"] == K.shape[0]
        bad += not ok
        print(f"{name:3s} job {job['job_id']}  circuits {n}  counts {K.shape[0]}  sha256 {'OK' if ok else 'MISMATCH'}")
print("all circuits match the jobs" if not bad else f"{bad} mismatches")
sys.exit(1 if bad else 0)
