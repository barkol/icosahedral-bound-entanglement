"""Tile rule of the null control (planned): use EXACTLY the tiles of the rho_ico job db12j6p4b8bs73aaofa0
(data/tiles_ico_db12j6.json = copy of two_copy_experiment/data/tiles.json) if every tile still passes the
filters of tiles9.py (CZ < 1 %, read-out < 3 %, T1 > 80 us, T2 > 50 us) at the current snapshot -> same hardware as
the rho_ico job, the most direct comparison. Otherwise re-select with kafelki9.step2 (MILP) on the current snapshot,
with the template of the rho_ico job (data/template.json, copied). -> data/tiles.json."""
import json, shutil
from common import DANE, LOGI, load_target, log_to
import tiles9 as KF

log = log_to(LOGI / "choice_tiles.log")


def main():
    t, tp = load_target()
    K = json.load(open(DANE / "tiles_ico_db12j6.json"))
    adj = KF.graph(t)
    bad = []
    for kind in ("kafelki9", "kafelki4"):
        for tile in K[kind]:
            S = set(tile)
            ok = all(KF.qubit_ok(t, q) for q in tile) and all(KF.cz_err(t, a, b) < KF.CZ_MAX
                                                                 for a in S for b in adj[a] if b in S)
            if not ok:
                bad.append(tile)
    meta = json.load(open(DANE / "target_ibm_aachen.meta.json"))
    if not bad:
        shutil.copyfile(DANE / "tiles_ico_db12j6.json", DANE / "tiles.json")
        log(f"task tiles rho_ico pass filters during calibration {meta['last_update_date']}: "
            f"{K['n9']} x 9 + {K['n4']} x 4 -> data/tiles.json (same qubits as db12j6p4b8bs73aaofa0)")
    else:
        log(f"tiles not meeting filters: {bad} -> new selection (kafelki9.step2)")
        KF.step2(t, json.load(open(DANE / "template.json")))


if __name__ == "__main__":
    main()
