"""Numbers and data for the experimental section of the article (BE on ibm_aachen, job db0cks6p9f3c73dakfeg).

Copy of experiment code (code/, original sha256 in code/SOURCE.sha256); experiment directory read-only.
Blocks (compute-if-missing, cache/ + bootstrap checkpoint every 100 replicas with generator state):
  A curves W(p), lambda(p), lambda16(p) (without code filter), spectrum rho_c^Gamma; bootstrap after shots B = 1000, seed 7
     -- same random sequence as in analysis.py, so for p = 0.14 reproduces sd from results/analysis_<job>.json bitwise;
  B readout variants: without mitigation, readout error scale 0.8 / 1.2 / 1.5 (bootstrap B = 200, seed 11);
  C Bernstein certificate: original (one-sided) and CORRECTED two-sided (code/strict.py: certify_dwustronny),
     sensitivity to variance x1.5 and x2;
  D number of CZ in preparing each state (from plan.qpy, ISA), width and depth;
  E ideal curves W(p), lambda(p) and ideal spectrum.
Output: be_numbers.json, data/fig_be_experiment.npz. Usage: python be_numbers.py"""
import json, os, sys, time, pickle
import numpy as np
TU = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(TU, "lib"))
sys.dont_write_bytecode = True
import analysis as A, strict as R, design as P                     # noqa: E402
from common import PLAN, WYNIKI, DANE                              # noqa: E402

JOB = "db0cks6p9f3c73dakfeg"
CACHE = os.path.join(TU, "cache"); os.makedirs(CACHE, exist_ok=True); os.makedirs(os.path.join(TU, "data"), exist_ok=True)
plan = json.load(open(PLAN / "plan.json")); prer = json.load(open(DANE / "plan_record.json"))
assert prer["plan_hash"] == plan["plan_hash"]
K, h = A.load_counts(WYNIKI / f"{JOB}.npz"); assert h == plan["plan_hash"], h
P0 = prer["p"]; assert P0 == 0.14
design = plan["design"]; pj = A.Proj(design)
PS = sorted(set(np.round(np.arange(0.0, 0.3001, 0.005), 3).tolist()) | {P0})
I0 = PS.index(P0)
EXP = json.load(open(WYNIKI / f"analysis_{JOB}.json"))


def ptA16(r):
    return r.reshape(4, 4, 4, 4).transpose(0, 3, 2, 1).reshape(16, 16)


def stats_full(E, p, slot_sets=None):
    r16 = A.rho_from(A.mix_expect(E, pj, p, slot_sets))
    st = A.stats_rho(r16, pj)
    r9 = A.code9(r16); rc = r9 / np.real(np.trace(r9))
    spec = np.linalg.eigvalsh(A.ptA9(rc))
    rn = r16 / np.real(np.trace(r16))
    st.update(lam16=float(np.linalg.eigvalsh(ptA16(rn)).min()), spec=spec)
    return st


def curves(Kx, Ainv_fn=None):
    e0, e1, Ainv = A.readout_cal(Kx, pj)
    if Ainv_fn is not None:
        Ainv = Ainv_fn(e0, e1)
    E, _ = A.slot_expect(A.slot_freqs(Kx, pj), Ainv, pj)
    out = [stats_full(E, p) for p in PS]
    return (np.array([o["W"] for o in out]), np.array([o["lam"] for o in out]), np.array([o["lam16"] for o in out]),
            np.array([o["tr_code"] for o in out]), np.array([o["spec"] for o in out]))


def boot(tag, B, seed, Ainv_fn=None):
    """Bootstrap after shots with checkpoint (generator state saved every 100 replicas)."""
    f = os.path.join(CACHE, f"boot_{tag}.pkl")
    st = pickle.load(open(f, "rb")) if os.path.exists(f) else dict(b=0, rng=np.random.default_rng(seed).bit_generator.state,
                                                                    W=[], lam=[], lam16=[], spec=[])
    rng = np.random.default_rng(); rng.bit_generator.state = st["rng"]
    t0 = time.time()
    while st["b"] < B:
        Kb = A.resample(K, rng)
        W, L, L16, _, S = curves(Kb, Ainv_fn)
        st["W"].append(W); st["lam"].append(L); st["lam16"].append(L16); st["spec"].append(S[I0]); st["b"] += 1
        if st["b"] % 100 == 0 or st["b"] == B:
            st["rng"] = rng.bit_generator.state
            pickle.dump(st, open(f + ".tmp", "wb")); os.replace(f + ".tmp", f)
            print(f"  [{tag}] {st['b']}/{B} ({time.time() - t0:.0f} s)", flush=True)
    return {k: np.array(st[k]) for k in ("W", "lam", "lam16", "spec")}


def Ainv_scaled(s):
    def fn(e0, e1):
        return A._Ainv_from(e0 * s, e1 * s, pj.N) if hasattr(A, "_Ainv_from") else R._Ainv_from(e0 * s, e1 * s, pj.N)
    return fn


def Ainv_none(e0, e1):
    return np.repeat(np.eye(16)[None], pj.N, 0)


out = dict(job=JOB, plan_hash=plan["plan_hash"], p_main=P0, ps=PS)
# ---------------------------------------------------------------- A
W, L, L16, TR, SPEC = curves(K)
bs = boot("podst", 1000, 7)
sdW, sdL, sdL16 = bs["W"].std(0, ddof=1), bs["lam"].std(0, ddof=1), bs["lam16"].std(0, ddof=1)
assert abs(W[I0] - EXP["liniowa"]["W"]) < 1e-12 and abs(L[I0] - EXP["liniowa"]["lam"]) < 1e-12, "point not compatible with analysis.py"
assert abs(sdW[I0] - EXP["boot_strzaly"]["sd_W"]) < 1e-12 and abs(sdL[I0] - EXP["boot_strzaly"]["sd_lam"]) < 1e-12, \
    "bootstrap does not reproduce analysis.py (seed 7)"
zW, zL = (W - 1) / sdW, L / sdL
ok = (zW >= 5) & (zL >= 5)
okno = [PS[i] for i in range(len(PS)) if ok[i]]
assert all(ok[PS.index(q)] for q in okno) and np.all(np.diff(np.flatnonzero(ok)) == 1), "okno p niespojne"
spec_sd = bs["spec"].std(0, ddof=1)
out["A"] = dict(W=W[I0], lam=L[I0], lam16=L16[I0], sd_lam16=sdL16[I0], z_lam16=L16[I0] / sdL16[I0], tr_code=TR[I0],
                sdW=sdW[I0], sdL=sdL[I0], zW=zW[I0], zL=zL[I0], okno_p=[min(okno), max(okno)],
                p_npt=[PS[i] for i in range(len(PS)) if L[i] < 0],
                tabela_p={f"{PS[i]:.3f}": dict(W=W[i], zW=zW[i], lam=L[i], zL=zL[i], lam16=L16[i]) for i in range(len(PS))},
                widmo=SPEC[I0].tolist(), widmo_sd=spec_sd.tolist(), B=1000, ziarno=7)
print(f"A: W {W[I0]:.5f} ({zW[I0]:.2f} sd), lam {L[I0]:.5f} ({zL[I0]:.2f} sd), lam16 {L16[I0]:+.5f} ({L16[I0] / sdL16[I0]:+.2f} sd), "
      f"okno p (oba >= 5 sd): {min(okno)}..{max(okno)}")
# ---------------------------------------------------------------- B
out["B"] = {}
for tag, fn in (("bez_mitygacji", Ainv_none), ("skala_0.8", Ainv_scaled(0.8)), ("skala_1.2", Ainv_scaled(1.2)),
                ("skala_1.5", Ainv_scaled(1.5))):
    Wv, Lv, L16v, TRv, _ = curves(K, fn)
    b = boot(tag, 200, 11, fn)
    sw, sl = b["W"][:, I0].std(ddof=1), b["lam"][:, I0].std(ddof=1)
    out["B"][tag] = dict(W=Wv[I0], lam=Lv[I0], lam16=L16v[I0], tr_code=TRv[I0], zW=(Wv[I0] - 1) / sw, zL=Lv[I0] / sl, B=200)
    print(f"B {tag}: W {Wv[I0]:.5f} ({(Wv[I0] - 1) / sw:+.1f} sd), lam {Lv[I0]:.5f} ({Lv[I0] / sl:+.1f} sd)")
# read: e qubits (range, qubit 127 on tile 22)
e0, e1, _ = A.readout_cal(K, pj)
t22 = [i for i, t in enumerate(plan["tiles"]) if 127 in t][0]
_a1, _a0, _b0, _b1 = plan["tiles"][t22]; q127 = [_a0, _a1, _b0, _b1].index(127)     # obwody.tile_layout: logical -> physical
KAL = json.load(open(WYNIKI / "calibration_before_submission.json"))["qubits"]["127"]
assert int(np.argmax(e1.ravel())) == t22 * 4 + q127, "largest e1 not on qubit 127"
out["odczyt"] = dict(e0_mediana=float(np.median(e0)), e1_mediana=float(np.median(e1)), e1_max=float(e1.max()),
                     kafelek_127=t22, e1_127=float(e1[t22, q127]), e1_127_IBM=KAL["prob_meas0_prep1"],
                     e_127_IBM=KAL.get("readout_error"), e1_drugi=float(np.sort(e1.ravel())[-2]))
# ---------------------------------------------------------------- C
fC = os.path.join(CACHE, "certificate.pkl")
if not os.path.exists(fC):
    comp = R.components(K, pj, P0)
    keep = {k: v for k, v in comp.items() if k not in ("per_set5", "per_setW")}
    pickle.dump(keep, open(fC, "wb"))
comp = pickle.load(open(fC, "rb"))
orig = R.certify(comp)
for v in ("emp", "wst", "naj"):
    assert abs(orig[v]["lam_dolna"] - EXP["scisle"]["bernstein"][v]["lam_dolna"]) < 1e-12, v
fix = {f"x{s}": R.certify_dwustronny(comp, var_scale=s) for s in (1.0, 1.5, 2.0)}
out["C"] = dict(alpha=R.ALPHA5, oryginal={v: orig[v] for v in ("emp", "wst", "naj")}, poprawiony=fix,
                lam_hat_u=orig["lam_hat_u"], lam_S=orig["lam_S"], lam_perp=orig["lam_perp"], norm_cross=orig["norm_cross"],
                reszta2=comp["reszta2"], Wu=comp["Wu"])
print(f"C: lam_dolna emp original {orig['emp']['lam_dolna']:+.5f} -> corrected {fix['x1.0']['emp']['lam_dolna']:+.5f}; "
      f"wst {fix['x1.0']['wst']['lam_dolna']:+.5f}; emp var x1.5 {fix['x1.5']['emp']['lam_dolna']:+.5f}, "
      f"wst var x1.5 {fix['x1.5']['wst']['lam_dolna']:+.5f}, x2 {fix['x2.0']['wst']['lam_dolna']:+.5f}; "
      f"CCNR Wu - tau emp {fix['x1.0']['emp']['Wu_dolna']:.5f}")
# ---------------------------------------------------------------- D
fD = os.path.join(CACHE, "cz.json")
if not os.path.exists(fD):
    from qiskit import qpy
    with open(PLAN / "plan.qpy", "rb") as fh:
        circs = qpy.load(fh)
    assert len(circs) == len(design["circuits"])
    cz = {}
    for c, (qc, ci) in enumerate(zip(circs, design["circuits"])):
        idx = {int(q): t for t, tile in enumerate(plan["tiles"]) for q in tile}
        n = np.zeros(pj.N, int)
        for ins in qc.data:
            if ins.operation.num_qubits == 2:
                a, b = (qc.find_bit(q).index for q in ins.qubits)
                assert idx.get(a) is not None and idx.get(a) == idx.get(b), "gate 2q outside tile"
                n[idx[a]] += 1
        for t, sl in enumerate(ci["tiles"]):
            key = f"stan_{sl[1]}" if sl[0] == "tomo" else "kal"
            cz.setdefault(key, set()).add(int(n[t]))
    json.dump({k: sorted(v) for k, v in cz.items()}, open(fD, "w"), indent=1)
out["D"] = dict(cz=json.load(open(fD)), szerokosc=plan["szerokosc"], aktywne=plan["aktywne_kubity"],
                glebokosc=plan["glebokosc"], czas_us=plan["czas_obwodu_us"], cz_obwod=plan["cz_na_obwod"])
print("D: CZ per state:", out["D"]["cz"])
# ---------------------------------------------------------------- E
rid = np.load(DANE / "ensemble4.npz")["rho"]
Wid, Lid = [], []
for p in PS:
    r = (1 - p) * rid + p * np.eye(9) / 9
    CODE = [a + 4 * b for a in range(3) for b in range(3)]           # ta sama kolejnosc co analiza.code9
    r16 = np.zeros((16, 16)); r16[np.ix_(CODE, CODE)] = r
    assert np.allclose(A.code9(r16), r)
    Wid.append(float(np.real(np.trace(pj.M16 @ r16))))
    Lid.append(float(np.linalg.eigvalsh(A.ptA9(r)).min()))
Wid, Lid = np.array(Wid), np.array(Lid)
r = (1 - P0) * rid + P0 * np.eye(9) / 9
spec_id = np.linalg.eigvalsh(A.ptA9(r))
out["E"] = dict(W=Wid[I0], lam=Lid[I0], widmo=spec_id.tolist(), normaR=float(np.linalg.svd(P.realign(rid, 3), compute_uv=False).sum()))
print(f"E: idealnie W {Wid[I0]:.4f}, lam {Lid[I0]:.5f}, ||R||_1 = {out['E']['normaR']:.6f}")
# ---------------------------------------------------------------- figure: data
fid = np.array(EXP["spojnosc"]["F_slotow"]); fsd = np.array(EXP["spojnosc"]["F_slotow_sd"])
np.savez(os.path.join(TU, "data", "fig_be_experiment.npz"), ps=np.array(PS), W=W, sdW=sdW, lam=L, sdL=sdL, lam16=L16, sdL16=sdL16,
         Wid=Wid, Lid=Lid, p0=P0, spec=SPEC[I0], spec_sd=spec_sd, spec_id=spec_id, fid=fid, fid_sd=fsd,
         slot_state=pj.slot_state, slot_tile=pj.slot_tile,
         z_names=np.array(["shot bootstrap", "MLE", "two-stage", "no readout\nmitigation", "readout\nerrors x0.8",
                           "readout\nerrors x1.5"]),
         zW=np.array([EXP["boot_strzaly"]["z_CCNR"], EXP["mle"]["z_CCNR"], EXP["boot_dwustopniowy"]["z_CCNR"],
                      out["B"]["bez_mitygacji"]["zW"], out["B"]["skala_0.8"]["zW"], out["B"]["skala_1.5"]["zW"]]),
         zL=np.array([EXP["boot_strzaly"]["z_PPT"], EXP["mle"]["z_PPT"], EXP["boot_dwustopniowy"]["z_PPT"],
                      out["B"]["bez_mitygacji"]["zL"], out["B"]["skala_0.8"]["zL"], out["B"]["skala_1.5"]["zL"]]),
         okno=np.array(out["A"]["okno_p"]))


def _js(x):
    if isinstance(x, dict):
        return {k: _js(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_js(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    return x


json.dump(_js(out), open(os.path.join(TU, "be_liczby.json.tmp"), "w"), indent=1)
os.replace(os.path.join(TU, "be_liczby.json.tmp"), os.path.join(TU, "be_numbers.json"))
print("-> be_numbers.json, data/fig_be_experiment.npz")
