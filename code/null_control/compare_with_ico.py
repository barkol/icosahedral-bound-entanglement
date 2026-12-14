"""Gate-level comparison of this plan with the rho_ico plan (two_copy_experiment/plan/plan.qpy, read only).
The designs are identical (same cycles, same seeded order, same tiles), so circuit c has the same slot type on every tile
in both plans. Checks, per (circuit, tile), on the instruction list restricted to the tile (delays = DD timing excluded,
DD pulses included):
  reference slot types (chi1..chi3) and read-out calibration circuits: IDENTICAL to the rho_ico job;
  member slot types: CZ count compared (they differ only in the preparation); the template core (instructions after the
  barrier: H, 4 x CSWAP, H, probe rotation, measurement) hashed by the plan code of both directories, must be identical. -> logs/compare_z_ico.log, plan/comparison_ico.json"""
import io, json
import numpy as np
from qiskit import qpy
from common import HERE, PLAN, PROTF, LOGI, atomic_json, log_to
import design as PR

log = log_to(LOGI / "compare_z_ico.log")


def tile_ops(qc, tile):
    S = set(tile)
    out = []
    for it in qc.data:
        qs = [qc.find_bit(q).index for q in it.qubits]
        if not set(qs) & S or it.operation.name == "delay":
            continue
        out.append((it.operation.name, tuple(qs), tuple(qc.find_bit(c).index for c in it.clbits),
                    tuple(round(float(p), 10) for p in it.operation.params)))
    return out


CORE_SNIPPET = r"""
import sys, json, hashlib, numpy as np
sys.dont_write_bytecode = True
import plan as P, design as PR, probes, tiles9 as KF
from common import DANE, load_target
try:
    from common import members; V = members()
except ImportError:
    from common import MUX; V = np.load(MUX / "data" / "ensemble4.npz")["V"].astype(complex)
t, _ = load_target(); S = probes.load()
K = json.load(open(DANE / "tiles.json")); tm = json.load(open(DANE / "template.json")); adj = KF.graph(t)
out = {}
for k in ("k2|P0|m0|m1|n", "k2|P0|m2|m3|f", "k2|P0|chi1|chi1|n", "k2|P0|chi1|chi1|f"):
    T = P.template_isa(k, S, V, tm, K, adj, t)
    out[k] = hashlib.sha256(repr(T["core"]).encode()).hexdigest()[:16]
print(json.dumps(out))
"""


def core_hashes(d):
    """Hash of the template core (instructions after the barrier) of member and reference types, computed by the
    plan code of directory d (python -B: nothing is written into d; the rho_ico directory is only read)."""
    import subprocess, sys
    r = subprocess.run([sys.executable, "-B", "-c", CORE_SNIPPET], cwd=str(d), capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"BLAD: rdzen w {d}: {r.stderr[-500:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


def main():
    pz = json.load(open(PLAN / "plan.json")); pi = json.load(open(PROTF / "plan" / "plan.json"))
    assert pz["design"]["circuits"] == pi["design"]["circuits"] and pz["tiles9"] == pi["tiles9"] and pz["tiles4"] == pi["tiles4"]
    cz_ = qpy.load(io.BytesIO((PLAN / "plan.qpy").read_bytes()))
    ci_ = qpy.load(io.BytesIO((PROTF / "plan" / "plan.qpy").read_bytes()))
    n_same_ref = n_ref = n_mem = 0
    dprep = []
    for c, ci in enumerate(pz["design"]["circuits"]):
        for kind, tiles, keys in (("9", pz["tiles9"], ci["t9"]), ("4", pz["tiles4"], ci["t4"])):
            for tile, key in zip(tiles, keys):
                A, B = tile_ops(cz_[c], tile), tile_ops(ci_[c], tile)
                if ci["kind"] == "kal" or PR.role(key) == "ref":
                    n_ref += 1; n_same_ref += A == B
                else:
                    n_mem += 1
                    dprep.append(sum(1 for x in A if x[0] == "cz") - sum(1 for x in B if x[0] == "cz"))
    rdzen = {d: core_hashes(d) for d in (HERE, PROTF)}
    same_core = rdzen[HERE] == rdzen[PROTF]
    out = dict(sloty_ref_i_kal=n_ref, identyczne_ref_i_kal=n_same_ref, sloty_czlonow=n_mem,
               rdzen_szablonu_sha256=dict(zero=rdzen[HERE], ico=rdzen[PROTF]), rdzen_identyczny_z_ico=same_core,
               roznica_CZ_czlonow_zero_minus_ico=dict(min=int(min(dprep)), max=int(max(dprep)), srednia=float(np.mean(dprep))))
    atomic_json(PLAN / "comparison_ico.json", out)
    log(f"references + readout calibration: {n_same_ref}/{n_ref} slots (circuit, tile) identical gate in gate with task "
        f"rho_ico; template core (H, 4 CSWAP, H, probe, measurement; n/f variants) identical to rho_ico: {same_core}; "
        f"member: {n_mem} slots, difference in CZ count "
        f"(zero - ico) in member slots: {out['roznica_CZ_czlonow_zero_minus_ico']}")
    assert n_same_ref == n_ref, "references differ from rho_ico task"
    assert same_core, "template differs from rho_ico task"


if __name__ == "__main__":
    main()
