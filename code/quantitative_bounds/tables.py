"""Collect data/parts/*.json -> data/summary.json + markdown tables (stdout) to REPORT.md."""
import glob, json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
P = [json.load(open(f)) for f in sorted(glob.glob(str(HERE / "data" / "parts" / "*.json")))]
F = json.load(open(HERE / "data" / "F_subspace.json"))


def f(x, n=4):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "inf"
    return f"{x:.{n}f}"


print("### Table A (named states): our lower bound | DPS-2 (lower) | explicit decomposition (upper)\n")
print("| state | F_lb | omega | D_tr | R_g | R_r | E_G | E_R (ours / upper) | BSA sep max (ours / DPS-2 / explicit) |")
print("|---|---|---|---|---|---|---|---|---|")
for r in P:
    if not r["id"].startswith("A_"):
        continue
    o, d, i = r["ours"], r["outer"]["dps2"], r["inner"]
    cell = lambda a, b: f"{f(o[a])} / {f(d[b])} / {f(i[b])}"
    print(f"| {r['id'][2:]} | {f(r['F_lb'],5)} | {f(r['omega'],5)} | {cell('D_tr','D_tr')} | {cell('R_g','R_g')} | "
          f"{cell('R_r','R_r')} | {f(o['E_G'],5)} / {f(d['EG'],5)} / {f(i['EG'],5)} | {f(o['E_R'],5)} / {f(i['ER'],5)} | "
          f"{f(o['BSA_sep_max'])} / {f(d['BSA_sep'])} / {f(i['BSA_sep'])} |")

print("\n### Table B (attack): summary over subspaces\n")
print("| subspace | r | F_lb | setting | broken | inconsistent with DPS-2 | min reserve D_tr (explicit - ours) | "
      "min reserve R_g | min reserve E_G | average ours/DPS-2 (D_tr, omega<F) |")
print("|---|---|---|---|---|---|---|---|---|---|")
summ = {}
for nm in F:
    if nm.startswith("_"):
        continue
    R = [r for r in P if r["subspace"] == nm and r["id"].startswith("B_")]
    if not R:
        continue
    br = [r["id"] for r in R if r["broken"]]
    inc = [r["id"] for r in R if r["inconsistent_vs_dps2"]]
    mD = min(r["inner"]["D_tr"] - r["ours"]["D_tr"] for r in R)
    mR = min(r["inner"]["R_g"] - r["ours"]["R_g"] for r in R)
    mG = min(r["inner"]["EG"] - r["ours"]["E_G"] for r in R)
    rat = [r["ours"]["D_tr"] / r["outer"]["dps2"]["D_tr"] for r in R if r["ours"]["D_tr"] > 0 and r["outer"]["dps2"]["D_tr"] > 1e-7]
    summ[nm] = dict(n=len(R), broken=br, inconsistent=inc, min_margin_D=mD, min_margin_Rg=mR, min_margin_EG=mG,
                    ratio_D_mean=float(np.mean(rat)) if rat else None, n_detected=len(rat))
    print(f"| {nm} | {R[0]['r']} | {f(F[nm]['F_lb'],5)} | {len(R)} | {len(br)} | {len(inc)} | {mD:.2e} | {mR:.2e} | {mG:.2e} | "
          f"{f(summ[nm]['ratio_D_mean'],3) if rat else '-'} ({len(rat)}) |")
allbr = [r["id"] for r in P if r["broken"]]
print("\nAll breaks:", allbr)
print("Niespojnosci z DPS-2:", [(r["id"], r["inconsistent_vs_dps2"]) for r in P if r["inconsistent_vs_dps2"]])
json.dump(dict(n=len(P), broken=allbr, per_subspace=summ, F=F), open(HERE / "data" / "summary.json", "w"), indent=1,
          default=float)
