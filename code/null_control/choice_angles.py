"""Choice of the two free angles (t_A, t_B) of the null range R = span{a*, a'(t_A)} (x) span{b*, b'(t_B)} (planned
rule, decided on the noise model only, before any data of this control).

Why: the members are fixed in the local frame (W in O(4), cel_zerowy.solve_W: Schmidt values and probe overlaps of the
rho_ico members), but the complements a', b' are free. They change the members in the qubit encoding and thereby the
state-dependent part of the systematic error of the calibration chain (y = f2 v + g2 r is exact only for white noise).
With the first rule (a', b' with the most spread components, t_A = 2.3222, t_B = 0.8194) the full plan pipeline gives in
the Aer model of Aachen an asymptotic F0 = +0.040 (aer), +0.051 (aer2x), +0.046 (koher) instead of 0, while rho_ico had
+0.007 (aer). A null control whose MODELLED bias is already ~2 sigma cannot separate "calibration artefact" from
"modelled noise". Rule: on an 8 x 8 grid t_A, t_B in {k pi/8}, screen the asymptotic F0 in the scenarios aer and koher
(cheap model below) and take the grid point minimising max(|F0_aer|, |F0_koher|); the full pipeline (plan.py
--dry-run, simulation.py, analysis.py --oczekiwane) is then run on the chosen point and reported, together with the first
rule's values (disclosed in README).

Screening model (cheaper than simulation.py, same noise model): every slot type is transpiled on the template
(plan.template_isa), remapped onto 9-tiles 0..1 and 4-tiles 0..1, staggered XY4 on the single-tile circuit
(dd_ab.add_dd), density-matrix simulation with symulacja.noisy_probs (read-out error inverted exactly), estimator as in
analiza.estimate (references fixed: they do not depend on the angles). Checkpoint per grid point in sim/angles/.
-> data/angles.json (chosen angles + table), logs/choice_angles.log"""
import json, sys, time
import multiprocessing as mp
import numpy as np
from common import DANE, SYM, LOGI, atomic_json, log_to, load_target, import_dd, members

log = log_to(LOGI / "choice_angles.log")
GRID = 8
_G = {}


def frame(t_, v):
    from target_null import complete_basis
    E = complete_basis(v.astype(complex)).real[:, 1:]
    return np.cos(t_) * E[:, 0] + np.sin(t_) * E[:, 1]


def members_for(tA, tB):
    z = np.load(DANE / "ensemble_null.npz")
    W, JA, JB = z["W"].real, z["JA"].real, z["JB"].real
    a, b = JA[:, 0], JB[:, 0]
    JA2 = np.column_stack([a, frame(tA, a)]); JB2 = np.column_stack([b, frame(tB, b)])
    return (np.kron(JA2, JB2) @ W).astype(complex)


def tile_probs(key, V, scen):
    import plan as PL, design as PR
    from qiskit import QuantumCircuit
    import simulation as SY
    t, S, tmpl, K, adj, plan, DD, colours = (_G[k] for k in ("t", "S", "tmpl", "K", "adj", "plan", "DD", "colours"))
    T = PL.template_isa(key, S, V, tmpl, K, adj, t)
    k2 = PR.parse(key)["k"] == 2
    tiles = K["kafelki9"][:2] if k2 else K["kafelki4"][:2]
    mpos = plan["mpos9"] if k2 else plan["mpos4"]
    coh = SY.coherent_params(t) if scen == "koher" else None
    out = []
    for tile in tiles:
        qc = QuantumCircuit(t.num_qubits)
        for op, qs, cl in PL.remap(T["ins"], T["roles"], tile, 0):
            if op.name != "measure":
                qc.append(op, qs)
        qc = DD.add_dd(qc, t, colours)
        mq = PL.meas_layout(tile, mpos)
        p = SY.noisy_probs(qc, t, mq, "aer", coh)
        out.append((p, [t["measure"][(q,)].error for q in mq]))
    return out


def y_of(key, probs):
    """Mean over tiles of the read-out-corrected estimator and population (exact inverse of the simulated read-out)."""
    import analysis as AN, design as PR, simulation as SY
    k2 = PR.parse(key)["k"] == 2
    ys, rs = [], []
    for p, eps in probs:
        e01 = np.array([[SY.RO_ASYM[0] * e for e in eps]]); e10 = np.array([[SY.RO_ASYM[1] * e for e in eps]])
        if k2:
            w = AN.weights(e01, e10, [(1, -1)] + [(1, 0)] * 4, AN.B5)[0]
            wr = AN.weights(e01, e10, [(1, 1)] + [(1, 0)] * 4, AN.B5)[0]
            s = -1.0 if PR.parse(key)["flip"] else 1.0
            ys.append(s * p @ w); rs.append(p @ wr)
        else:
            ys.append(p @ AN.weights(e01, e10, [(1, 0)] * 4, AN.B4)[0]); rs.append(0.0)
    return float(np.mean(ys)), float(np.mean(rs))


def F_from(yref, ymem, S):
    import design as PR
    P = S["probes"]["P0"]
    r2 = [k for k in yref if k.startswith("k2")]
    v2 = np.array([P["ref2"][",".join(PR.parse(k)["states"])] for k in r2])
    Y2 = np.array([yref[k][0] for k in r2]); R2 = np.array([yref[k][1] for k in r2])
    (f2, g2), *_ = np.linalg.lstsq(np.column_stack([v2, R2]), Y2, rcond=None)
    v1 = np.array([P["ref1"][r] for r in ("chi1", "chi2", "chi3")])
    Y1 = np.array([yref[f"k1|P0|{r}"][0] for r in ("chi1", "chi2", "chi3")])
    f1, b1 = np.polyfit(v1, Y1, 1)
    m2k = [k for k in ymem if k.startswith("k2")]; m1k = [k for k in ymem if k.startswith("k1")]
    ens2 = np.mean([ymem[k][0] for k in m2k]); rens = np.mean([ymem[k][1] for k in m2k])
    ens1 = np.mean([ymem[k][0] for k in m1k])
    m2 = (ens2 - g2 * rens) / f2; m1 = (ens1 - b1) / f1
    off = [ (ymem[k][0] - g2 * ymem[k][1]) / f2 for k in m2k if PR.parse(k)["states"][0] != PR.parse(k)["states"][1]]
    return dict(F=float(1 - m1 ** 2 / m2), m1=float(m1), m2=float(m2), pozadiag=float(np.mean(off)))


def _work(args):
    kind, payload, scen = args
    import design as PR
    types2, types1 = PR.slot_types()
    if kind == "ico":                                                # validation of the screening model on rho_ico
        from common import MUX
        keys = [k for k in types2 + types1 if PR.role(k) == "cel"]
        V = np.load(MUX / "data" / "ensemble4.npz")["V"].astype(complex)
        f = SYM / "angles" / f"ico_{scen}.json"
    elif kind == "ref":
        keys = [k for k in types2 + types1 if PR.role(k) == "ref"]
        V = members()
        f = SYM / "angles" / f"ref_{scen}.json"
    else:
        tA, tB = payload
        keys = [k for k in types2 + types1 if PR.role(k) == "cel"]
        V = members_for(tA, tB)
        f = SYM / "angles" / f"target_{scen}_{tA:.6f}_{tB:.6f}.json"
    if f.exists():
        return str(f)
    out = {k: y_of(k, tile_probs(k, V, scen)) for k in keys}
    atomic_json(f, dict(payload=payload, y=out))
    return str(f)


def main():
    import plan as PL, tiles9 as KF, probes
    t, _ = load_target()
    plan = json.load(open(PL.PLAN / "plan.json"))
    DD = import_dd()
    _G.update(t=t, S=probes.load(), tmpl=json.load(open(DANE / "template.json")), K=json.load(open(DANE / "tiles.json")),
              adj=KF.graph(t), plan=plan, DD=DD, colours=DD.bipartite_colours(t))
    (SYM / "angles").mkdir(exist_ok=True)
    z = json.load(open(DANE / "probes.json"))
    t0A, t0B = z.get("katy_regula1", z["katy_dopelnien"])
    grid = [(round(i * np.pi / GRID, 6), round(j * np.pi / GRID, 6)) for i in range(GRID) for j in range(GRID)]
    grid.append((round(t0A, 6), round(t0B, 6)))                      # first rule (spread), for the record
    tasks = [("ref", None, s) for s in ("aer", "koher")] + [("ico", None, s) for s in ("aer", "koher")] + [("cel", g, s) for g in grid for s in ("aer", "koher")]
    t0 = time.time()
    with mp.get_context("fork").Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 13) as pool:
        for j, f in enumerate(pool.imap_unordered(_work, tasks)):
            if (j + 1) % 20 == 0:
                log(f"  {j + 1}/{len(tasks)} [{time.time() - t0:.0f} s]")
    S = _G["S"]
    ref = {s: json.load(open(SYM / "angles" / f"ref_{s}.json"))["y"] for s in ("aer", "koher")}
    rows = []
    for g in grid:
        r = dict(tA=g[0], tB=g[1])
        for s in ("aer", "koher"):
            ym = json.load(open(SYM / "angles" / f"target_{s}_{g[0]:.6f}_{g[1]:.6f}.json"))["y"]
            r[s] = F_from(ref[s], ym, S)
        r["kryterium"] = max(abs(r["aer"]["F"]), abs(r["koher"]["F"]))
        rows.append(r)
    ico = {s: F_from(ref[s], json.load(open(SYM / "angles" / f"ico_{s}.json"))["y"], S) for s in ("aer", "koher")}
    S_ico = json.load(open(__import__("wspolne").PROTF / "data" / "probes.json"))
    log(f"validation of screening on rho_ico: F aer {ico['aer']['F']:.4f}, koher {ico['koher']['F']:.4f} (full rho_ico pipeline rho_ico: "
        f"0.1179 / 0.1107; ideal {S_ico['probes']['P0']['F']:.4f})")
    best = min(rows[:-1], key=lambda r: r["kryterium"])
    first = rows[-1]
    Fa = np.array([r["aer"]["F"] for r in rows[:-1]])
    log(f"grid {GRID}x{GRID}: F0_aer (screening) min {Fa.min():+.4f}, median {np.median(Fa):+.4f}, max {Fa.max():+.4f}")
    log(f"rule 1 (distribution of components) tA {first['tA']:.4f} tB {first['tB']:.4f}: F0 aer {first['aer']['F']:+.4f}, koher "
        f"{first['koher']['F']:+.4f} (screening)")
    log(f"CHOSEN tA {best['tA']:.4f} tB {best['tB']:.4f}: F0 aer {best['aer']['F']:+.4f}, koher {best['koher']['F']:+.4f}, "
        f"background aer {best['aer']['pozadiag']:+.5f}")
    atomic_json(DANE / "angles.json", dict(regula=__doc__.split("Screening")[0].strip(), siatka=GRID, wybor=best,
                                         regula1=first, ico_przesiew=ico, tabela=rows))


if __name__ == "__main__":
    main()
