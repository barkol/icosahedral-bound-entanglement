"""End-to-end ideal test: the planned estimator (analiza.estimate) on the EXACT noiseless distributions of every
(circuit, tile) of the plan (logical circuit of the slot type, verified equal to the wide ISA circuit tile marginal by
plan.py --simulate; read-out calibration circuits = their exact patterns) must give F = 0, m1 = 1/4, m2 = 1/16.
-> logs/test_ideal.log"""
import json
import numpy as np
from common import DANE, LOGI, log_to, members
import analysis as AN, plan as PL, design as PR, probes
import circuits as OB

log = log_to(LOGI / "test_ideal.log")


def main():
    su = AN.load_setup()
    st = json.load(open(PL.PLAN / "sim_status.json"))
    assert st["status"] == "ok" and st["plan_hash"] == su["plan"]["plan_hash"], "first plan.py --simulate"
    S = probes.load(); V = members()
    cache = {}
    d = su["plan"]["design"]
    E9 = np.zeros((su["C"], su["n9"], 32)); E4 = np.zeros((su["C"], su["n4"], 16))
    for c, ci in enumerate(d["circuits"]):
        for arr, keys, nb in ((E9, ci["t9"], 5), (E4, ci["t4"], 4)):
            for i, k in enumerate(keys):
                if ci["kind"] == "kal":
                    arr[c, i, sum(int(b) << j for j, b in enumerate(k[:nb]))] = 1
                else:
                    if k not in cache:
                        cache[k] = OB.probs_logical(PL.logical_circuit(k, S, V))
                    arr[c, i] = cache[k]
    n = su["plan"]["shots"]
    e = AN.estimate(E9 * n, E4 * n, su, detail=True)["P0"]
    log(f"ideal distributions (all {su['C']} circuits x {su['n9'] + su['n4']} tiles): F = {e['F']:.2e}, m1 = {e['m1']:.12f}, "
        f"m2 = {e['m2']:.12f}, f1 = {e['f1']:.9f}, b1 = {e['b1']:.1e}, f2 = {e['f2']:.9f}, g2 = {e['g2']:.1e}, off-diagonal "
        f"{e['offdiag_mean']:.1e}")
    assert abs(e["F"]) < 1e-9 and abs(e["m1"] - 0.25) < 1e-9 and abs(e["m2"] - 1 / 16) < 1e-9


if __name__ == "__main__":
    main()
