#!/usr/bin/env python3
"""Figure 2 (single-copy experiment on ibm_aachen), data layer: reads data/fig_be_experiment.npz (written by
code/single_copy_numbers/be_numbers.py) and data/single_copy_reanalysis/results.json (written by
code/single_copy_reanalysis/reanalysis.py), writes data/fig2.json."""
import os, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..", "..")
d = np.load(os.path.join(HERE, "data", "fig_be_experiment.npz"))
j = json.load(open(os.path.join(ROOT, "data", "single_copy_reanalysis", "results.json")))
R = j["results"]; full = R["full"]["mit"]
out = {k: d[k].tolist() for k in ["ps", "W", "sdW", "Wid", "lam", "sdL", "lam16", "sdL16", "Lid", "okno"]}
out["p0"] = float(d["p0"])
out["p0_point"] = {k: full["point"][k] for k in ("W", "lam", "lam16", "omega")}
out["p0_sd_two"] = {k: full["two_stage"]["sd"][k] for k in ("W", "lam", "lam16")}
out["p0_sd_shot"] = {k: full["shot"]["sd"][k] for k in ("W", "lam", "lam16")}
zn = [str(s) for s in d["z_names"]]; zW = dict(zip(zn, d["zW"].tolist())); zL = dict(zip(zn, d["zL"].tolist()))
rows = [("two-stage", full["two_stage"]["zW"], full["two_stage"]["zL"], "two"),
        ("two-stage, without tile of q127", R["ex_t127_m"]["mit"]["two_stage"]["zW"], R["ex_t127_m"]["mit"]["two_stage"]["zL"], "two"),
        ("two-stage, without 3 worst-readout tiles", R["ex_worst3_m"]["mit"]["two_stage"]["zW"], R["ex_worst3_m"]["mit"]["two_stage"]["zL"], "two"),
        ("shot bootstrap", zW["shot bootstrap"], zL["shot bootstrap"], "shot"),
        ("maximum likelihood", zW["MLE"], zL["MLE"], "shot"),
        ("no readout mitigation", zW["no readout\nmitigation"], zL["no readout\nmitigation"], "shot"),
        ("readout errors x0.8", zW["readout\nerrors x0.8"], zL["readout\nerrors x0.8"], "shot"),
        ("readout errors x1.5", zW["readout\nerrors x1.5"], zL["readout\nerrors x1.5"], "shot")]
out["z_rows"] = [dict(label=a, zW=b, zL=c, boot=e) for a, b, c, e in rows]
tiles = []
for t in j["tiles"]:
    wo = t["without_tile"]
    tiles.append(dict(tile=t["tile"], dW=wo["W"] - full["point"]["W"], dlam=wo["lam"] - full["point"]["lam"],
                      Fmin=min(s["F"] for s in t["slots"]), leak_max=max(s["leak"] for s in t["slots"]), ro_max=t["ro_max"]))
out["tiles"] = tiles; out["t127"] = j["t127"]
json.dump(out, open(os.path.join(HERE, "data", "fig2.json"), "w"), indent=1)
print("z rows:"); [print("  %-42s %6.2f %6.2f" % (r["label"], r["zW"], r["zL"])) for r in out["z_rows"]]
dW = np.array([t["dW"] for t in tiles]); dl = np.array([t["dlam"] for t in tiles])
print("dW*1e3 range", dW.min() * 1e3, dW.max() * 1e3, " dlam*1e3", dl.min() * 1e3, dl.max() * 1e3)
print("Fmin", sorted(round(t["Fmin"], 3) for t in tiles)[:4], " worst tile", min(tiles, key=lambda t: t["Fmin"])["tile"])
