"""Review of budget split 100 s (and 115 s) for icosahedral state: share of states I/9, witness share CCNR.
-> data/allocation_icosahedron.json (resumable after keys)."""
import json, os, sys
import numpy as np
sys.path.insert(0, ".")
import candidate_mc as K
B = np.load("optimisation/best_states.npz"); r = B["ref_ikosaedr"].real
F = "data/allocation_icosahedron.json"
res = json.load(open(F)) if os.path.exists(F) else {}
for scen in ("aer", "pesym"):
    for sec in (100,):
        for fc in (0.06, 0.12, 0.2):
            for fw in (0.1, 0.2):
                key = f"{scen}_{sec}_{fc}_{fw}"
                if key in res:
                    continue
                name = f"ikosaedr"
                # mc() writes file after (name, scen, sec) -> separate path via temporary name
                out_f = f"data/cand_{name}_{scen}_{sec}.json"
                tmp = None
                if os.path.exists(out_f):
                    tmp = out_f + ".bak"; os.replace(out_f, tmp)
                o = K.mc(name, r, "33", scen, sec, (0.1, 0.12, 0.14, 0.16), reps=200, frac_comp=fc, frac_ccnr=fw)
                os.remove(out_f)
                if tmp:
                    os.replace(tmp, out_f)
                res[key] = {pk: dict(z_ccnr=v["z_ded"], z_ppt=v["z_pt"], truth=v["truth"]) for pk, v in o["p"].items()}
                best = max(res[key].items(), key=lambda kv: min(kv[1]["z_ccnr"], kv[1]["z_ppt"]))
                print(key, "najlepsze p", best[0], "z_CCNR %.1f z_PPT %.1f" % (best[1]["z_ccnr"], best[1]["z_ppt"]), flush=True)
                json.dump(res, open(F + ".tmp", "w"), indent=1); os.replace(F + ".tmp", F)
