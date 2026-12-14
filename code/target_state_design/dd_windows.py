"""Idle windows and XY4 blocks (policy dd_ab.add_dd, only import) for ISA single-copy circuits on ibm_aachen.
Result -> data/dd_windows.json."""
import json, sys
import numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "../dynamical_decoupling")
import dd_ab
from target_backend import load_target, SnapBackend
from circuits_be import to_isa, n2q, pauli_setting
from ensemble_r2 import build as build_r2, schmidt2_circuit
from states import pyramid
from single_copy_states import LAYOUT

t = load_target("ibm_aachen"); bk = SnapBackend(t)
col = dd_ab.bipartite_colours(t)
B, q, _ = build_r2(pyramid()[0])
out = []
for i in range(B.shape[1]):
    for basis in (("Z",) * 4, ("X", "Y", "X", "Y")):
        isa = to_isa(pauli_setting(schmidt2_circuit(B[:, i], f"z{i}"), basis), bk, layout=LAYOUT)
        Bc = dd_ab.add_dd(isa, t, col)
        nblk = sum(1 for ins in Bc.data if ins.operation.name == "y" or (ins.operation.name == "x")) - sum(1 for ins in isa.data if ins.operation.name == "x")
        dur = dd_ab.schedule_times(isa, t)
        T = max(st + 0 for _, _, st, _ in dur) * t.dt * 1e6
        out.append(dict(member=i, basis="".join(basis), n2q=n2q(isa), dd_pulses_added=int(nblk), dd_blocks=int(nblk // 4),
                        last_start_us=T))
json.dump(out, open("data/dd_windows.json", "w"), indent=1)
print("CZ", sorted(set(o["n2q"] for o in out)), "XY4 blocks on the circuit", sorted(set(o["dd_blocks"] for o in out)),
      "czas do ostatniej instrukcji [us] max %.2f" % max(o["last_start_us"] for o in out))
