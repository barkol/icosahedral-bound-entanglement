"""Choice of (N, p) for a budget of ~200 s such that the STRICT certificate (strict.py, Bernstein, variant 'emp' = variance from
the data) passes for PPT and CCNR in all 4 scenarios. For every configuration R realizations of the counts (bias of lambda^
included). Rule (fixed before the data): max_{N,p} min_scen min( lam_dolna_emp / tau_S , (Wu_dolna_emp - 1) / tau_W )
(averages over realizations); in addition the fraction of realizations in which both certificates pass is reported.
-> data/choice_strict.json (resumable), data/choice_p.json (N, p for plan.py)."""
import json, sys
import multiprocessing as mp
import numpy as np
from common import DANE, LOGI, atomic_json, log_to

BUDZET_KONS = 200.0
NS = (20, 23)
PS = (0.12, 0.14, 0.16, 0.18)
SCEN = ("aer", "pesym", "koher", "koher_kaf")
R = 4
F = DANE / "choice_strict.json"


def one(args):
    N, scen = args
    import analysis as A, simulation as S, strict as SC, design as P
    d = S.design_for(N)
    shots = P.shots_for_budget(d["n_circuits"], BUDZET_KONS)
    d["shots"] = shots
    pj = A.Proj(d)
    rh, ro = S.tile_states(d["tiles"], scen); Pt, Pk = S.prob_table(rh, ro)
    Pc = S.prob_circuits(d, Pt, Pk).reshape(-1, 16)
    tr = S.truth(d, rh, PS)
    out = {}
    for p in PS:
        rows = []
        for r in range(R):
            rng = np.random.default_rng(100 * N + 10 * r + SCEN.index(scen))
            K = rng.multinomial(shots, Pc).reshape(d["n_circuits"], N, 16)
            c = SC.certify(SC.components(K, pj, p))
            rows.append(dict(lam=c["emp"]["lam_dolna"], Wu=c["emp"]["Wu_dolna"], tS=c["emp"]["tau_S"], tW=c["emp"]["tau_W"],
                             lam_wst=c["wst"]["lam_dolna"], Wu_wst=c["wst"]["Wu_dolna"], lam_hat=c["lam_hat_u"],
                             ok=bool(c["emp"]["ppt"] and c["emp"]["ccnr"])))
        m = {k: float(np.mean([x[k] for x in rows])) for k in ("lam", "Wu", "tS", "tW", "lam_wst", "Wu_wst", "lam_hat")}
        m.update(frac_ok=float(np.mean([x["ok"] for x in rows])), prawda_lam=tr[p]["lam_unnorm"], prawda_Wu=tr[p]["Wu"],
                 score=min(m["lam"] / m["tS"], (m["Wu"] - 1) / m["tW"]))
        out[str(p)] = m
    return f"N{N}_{scen}", dict(N=N, scen=scen, shots=shots, n_circuits=d["n_circuits"], p=out)


if __name__ == "__main__":
    log = log_to(LOGI / "choice_strict.log")
    res = json.load(open(F)) if F.exists() else {}
    jobs = [(N, s) for N in NS for s in SCEN if f"N{N}_{s}" not in res]
    with mp.get_context("fork").Pool(min(8, max(1, len(jobs)))) as pool:
        for key, o in pool.imap_unordered(one, jobs):
            res[key] = o; atomic_json(F, res)
            log(key + f" ({o['shots']} strz.): " + "; ".join(
                f"p={p}: PPT {v['lam']:+.4f} CCNR {v['Wu']:.4f} ok {v['frac_ok']:.2f}" for p, v in o["p"].items()))
    best = None
    for N in NS:
        for p in PS:
            sc = min(res[f"N{N}_{s}"]["p"][str(p)]["score"] for s in SCEN)
            fr = min(res[f"N{N}_{s}"]["p"][str(p)]["frac_ok"] for s in SCEN)
            log(f"N={N} p={p}: min result {sc:+.3f}, min pass rate {fr:.2f}")
            if best is None or (sc, N) > best[0]:
                best = ((sc, N), N, p, fr)
    (sc, _), N, p, fr = best
    atomic_json(DANE / "choice_p.json", dict(
        regula=f"budget {BUDZET_KONS:.0f} s (293 us + 45 ms): max_(N,p) min_scen min(lam_dolna_emp/tau_S, (Wu_dolna_emp-1)/tau_W), "
               f"scen = aer, pesym, koher, koher_kaf, {R} realizations; tie -> larger N",
        N=N, p=p, min_wynik=sc, min_odsetek_zdanych=fr, budzet_kons_s=BUDZET_KONS, poprzedni=dict(N=20, p=0.14, budzet=95)))
    log(f"SELECTION: N = {N}, p = {p}, min result {sc:+.3f}, min pass rate {fr:.2f}")
