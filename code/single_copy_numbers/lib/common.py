"""Shared tools of directory single_copy_experiment (no side effects on import).
Feasibility study directory is read-only (sys.dont_write_bytecode)."""
import hashlib, json, os, sys, time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[2] / "single_copy_experiment"   # experiment data are read-only
assert HERE.is_dir(), HERE
FEAS = HERE.parent / "target_state_design"
if str(FEAS) not in sys.path:
    sys.path.append(str(FEAS))
DANE = HERE / "data"
LOGI = HERE / "logs"
PLAN = HERE / "plan"
WYNIKI = HERE / "results"
LOGI.mkdir(exist_ok=True)          # logs are not archived; the directory is created on a fresh copy
for _d in (DANE, LOGI, PLAN, WYNIKI):
    assert _d.is_dir(), _d          # COPY: we create nothing in experiment directory

# ---- model czasu QPU ---------------------------------------------------------------------------------------------
# fit to 3 tasks of the companion paper (ibm_kingston; integer quantum_seconds): t = 264 us * shots + 45 ms * circuits
#   K0  davcatil7guc73celmfg 226 obw x 7500 = 457 s; V1 davrueql7guc73cfdvu0 253 x 7500 = 512 s;
#   A/B davona84oijs73e7ufdg 114 circuits, 356 000 shots = 99 s
US_FIT, OVH_FIT = 264e-6, 0.045
US_KONS = 293e-6                    # planning assumption (with overhead) -- conservative model: 293 us * shots + 45 ms * circuits
MARGINES_S = 15                     # --submit refuses when remaining < est_cons + 15 s


def czas_fit(shots_total, n_circ):
    return US_FIT * shots_total + OVH_FIT * n_circ


def czas_kons(shots_total, n_circ):
    return US_KONS * shots_total + OVH_FIT * n_circ


def log_to(path):
    f = open(path, "a")

    def log(*a):
        s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
        print(s, flush=True)
        f.write(s + "\n"); f.flush()
    return log


def atomic_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, default=float)
    os.replace(tmp, path)


def atomic_npz(path, **arr):
    import numpy as np
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, **arr)
    os.replace(tmp, path)


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_target_snapshot(path=None):
    import pickle
    p = Path(path) if path else DANE / "target_ibm_aachen.pkl"
    if not p.exists():
        p = FEAS / "data" / "target_ibm_aachen_20261003.pkl"
    return pickle.load(open(p, "rb")), p
