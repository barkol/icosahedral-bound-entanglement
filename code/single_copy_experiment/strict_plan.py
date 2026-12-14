"""Certificate planning (strict.py) for the plan: expected counts (no fluctuations) in each scenario,
PPT/CCNR limits (inserted / emp = numbers from data / worst), shot multiplier needed for precise PPT, seconds,
profit from optimal allocation settings, sensitivity to p. Restartable after keys -> data/strict_plan.json."""
import json, sys
import multiprocessing as mp
import numpy as np
from common import DANE, PLAN, LOGI, atomic_json, log_to, czas_kons, OVH_FIT, US_KONS

F = DANE / "strict_plan.json"


def one(args):
    scen, p = args
    import analysis as A, simulation as S, strict as R
    plan = json.load(open(PLAN / "plan.json")); d = plan["design"]; pj = A.Proj(d)
    rh, ro = S.tile_states(d["tiles"], scen); Pt, Pk = S.prob_table(rh, ro); Pc = S.prob_circuits(d, Pt, Pk)
    K = Pc * d["shots"]
    comp = R.components(K, pj, p); c = R.certify(comp)
    out = dict(scen=scen, p=p, cert={v: c[v] for v in ("wst", "emp", "naj")}, lam_hat_u=c["lam_hat_u"], Wu=c["Wu"])
    if p == plan["p"]:
        f_alloc, gain = R.optimal_allocation(comp, d["mult"])
        out["przydzial_zysk_wariancji_S"] = gain
        C, n = d["n_circuits"], d["shots"]
        for v in ("emp", "wst"):
            f = R.shots_needed(K, pj, p, v=v)
            out[f"mnoznik_{v}"] = f
            out[f"sekundy_{v}"] = czas_kons(C * n * f, C)
    return f"{scen}_{p}", out


if __name__ == "__main__":
    log = log_to(LOGI / "strict_plan.log")
    res = json.load(open(F)) if F.exists() else {}
    plan = json.load(open(PLAN / "plan.json"))
    jobs = [(s, p) for s in ("aer", "pesym", "koher", "koher_kaf") for p in (plan["p"], 0.12, 0.16) if f"{s}_{p}" not in res]
    with mp.get_context("fork").Pool(min(12, max(1, len(jobs)))) as pool:
        for key, o in pool.imap_unordered(one, jobs):
            res[key] = o
            atomic_json(F, res)
            e = o["cert"]["emp"]; w = o["cert"]["wst"]
            log(f"{key}: emp PPT {e['lam_dolna']:+.5f} CCNR {e['Wu_dolna']:.4f} | wst PPT {w['lam_dolna']:+.5f} CCNR "
                f"{w['Wu_dolna']:.4f}" + (f" | multiplier emp {o['mnoznik_emp']:.2f} ({o['sekundy_emp']:.0f} s), wst "
                                          f"{o['mnoznik_wst']:.2f} ({o['sekundy_wst']:.0f} s), allocation x{o['przydzial_zysk_wariancji_S']:.2f}"
                                          if "mnoznik_emp" in o else ""))
