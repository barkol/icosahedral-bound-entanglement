"""Shared tools of null_control (null control of the multi-copy F protocol; copy of
two_copy_experiment/common.py + members() of the null target). No side effects on import except creating
data/ logs/ plan/ results/ sim/. Modules two_copy_experiment, single_copy_experiment,
target_state_design, dynamical_decoupling, gap_witness are only READ."""
import hashlib, json, os, sys, time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
WARSZ = HERE.parent
MUX = WARSZ / "single_copy_experiment"          # read only: circuits.schmidt2_circuit, ensemble4.npz, tile filters
FEAS = WARSZ / "target_state_design"       # read only: cel_backend (SnapBackend, Aer noise model)
DDAB = WARSZ / "dynamical_decoupling"                       # read only: staggered XY4 (add_dd, check_pair)
LUKA = WARSZ / "gap_witness"          # read only: F_numeric, ikosaedr
PROTF = WARSZ / "two_copy_experiment"          # read only: the rho_ico job (plan, tiles, result db12j6p4b8bs73aaofa0)
DANE, LOGI, PLAN, WYNIKI, SYM = (HERE / d for d in ("data", "logs", "plan", "results", "sim"))
for _d in (DANE, LOGI, PLAN, WYNIKI, SYM):
    _d.mkdir(exist_ok=True)

INSTANCE = "ibm-account"
BACKEND = "ibm_aachen"
REPO = HERE.parents[1]                                # root of the authors' git repository (git checks before submission)

# ---- QPU time model ---------------------------------------------------------------------------------------------
# conservative planning model (as in the single-copy experiment): 293 us per circuit shot + 45 ms per circuit.
# Check on the last Aachen job db0cks6p9f3c73dakfeg: 208 circuits x 3100 shots -> 171 s billed; the conservative model
# gives 198.3 s (1.16x over), the fit 45 ms/circ + 250.6 us/shot reproduces 171 s.
US_KONS, OVH = 293e-6, 0.045
US_FIT_AACHEN = (171.0 - OVH * 208) / (208 * 3100)
MARGINES_S = 15.0


def members():
    """Ensemble members of the NULL target (columns of V, 9-dim, index 3a + b), data/ensemble_null.npz (target_null.py)."""
    import numpy as np
    p = DANE / "ensemble_null.npz"
    if not p.exists():
        raise SystemExit("ERROR: missing data/ensemble_null.npz (run target_null.py first)")
    return np.load(p)["V"].astype(complex)


def czas_kons(shots_total, n_circ):
    return US_KONS * shots_total + OVH * n_circ


def czas_fit(shots_total, n_circ):
    return US_FIT_AACHEN * shots_total + OVH * n_circ


def log_to(path):
    f = None

    def log(*a):
        nonlocal f
        if f is None:                                  # opened lazily: importing never touches the log file
            f = open(path, "a")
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


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(p):
    return sha256_bytes(Path(p).read_bytes())


def load_target(path=None):
    import pickle
    p = Path(path) if path else DANE / "target_ibm_aachen.pkl"
    if not p.exists():
        raise SystemExit(f"ERROR: missing shutter target {p}")
    return pickle.load(open(p, "rb")), p


def import_feas():
    """cel_backend from the feasibility study (read only)."""
    if str(FEAS) not in sys.path:
        sys.path.append(str(FEAS))
    import target_backend
    return cel_backend


def import_dd():
    if str(DDAB) not in sys.path:
        sys.path.append(str(DDAB))
    import dd_ab
    return dd_ab


def import_mux_obwody():
    """schmidt2_circuit / emb9 / tile_layout of the BE experiment, loaded by path under another module name
    (this directory has its own circuits.py)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("mux_obwody", MUX / "circuits.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def import_mux_kafelki():
    import importlib.util
    if str(MUX) not in sys.path:
        sys.path.append(str(MUX))                      # tiles.py imports wspolne of MUX: load it under MUX path
    spec = importlib.util.spec_from_file_location("mux_kafelki", MUX / "tiles.py")
    m = importlib.util.module_from_spec(spec)
    # MUX/tiles.py does `from wspolne import ...`; make sure it resolves to MUX/common.py, not ours
    saved = sys.modules.pop("wspolne", None)
    sys.path.insert(0, str(MUX))
    try:
        spec.loader.exec_module(m)
    finally:
        sys.path.remove(str(MUX))
        sys.modules.pop("wspolne", None)
        if saved is not None:
            sys.modules["wspolne"] = saved
    return m
