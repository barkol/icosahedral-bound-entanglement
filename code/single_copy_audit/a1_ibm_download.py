"""Audit: read-only task db0cks6p9f3c73dakfeg from IBM; write raw bits to data/ (independent copy)."""
import json, numpy as np
from qiskit_ibm_runtime import QiskitRuntimeService
svc = QiskitRuntimeService(name="ibm-account")
job = svc.job("db0cks6p9f3c73dakfeg")
meta = dict(status=str(job.status()), backend=job.backend().name, tags=job.tags, creation=str(job.creation_date),
            metrics=job.metrics())
try:
    inp = job.inputs
    pubs = inp["pubs"]
    meta["n_pubs_input"] = len(pubs)
    meta["names_input"] = [p[0].name for p in pubs]
    meta["shots_input"] = [ (p[2] if len(p) > 2 else None) for p in pubs][:3]
    meta["options"] = str(inp.get("options"))[:2000]
    from qiskit import qpy
    with open("data/ibm_inputs.qpy", "wb") as f:
        qpy.dump([p[0] for p in pubs], f)
except Exception as e:
    meta["inputs_error"] = repr(e)
res = job.result()
raw = {}
for c, pub in enumerate(res):
    ba = pub.data.c
    raw[f"c{c:03d}"] = ba.array
meta["n_results"] = len(res); meta["shape0"] = list(res[0].data.c.array.shape); meta["num_bits"] = res[0].data.c.num_bits
np.savez("data/ibm_bits_audit.npz", **raw)
json.dump(meta, open("data/ibm_meta_audit.json", "w"), indent=1, default=str)
print(json.dumps({k: v for k, v in meta.items() if k not in ("names_input",)}, indent=1, default=str)[:3000])
