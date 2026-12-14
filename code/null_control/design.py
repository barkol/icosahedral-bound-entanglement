"""Design of the job (slot types, balanced latin-shift assignment to tiles, circuit order). No side effects on import.

Slot type keys:
  "k2|P|x|y|w": 2-copy circuit, probe P, copy 1 prepared in x, copy 2 in y; x, y in {m0..m3} (ensemble members)
              or {chi1, chi2, chi3} (references); w = n (measure Z_anc) or f (X on the ancilla before measurement).
  "k1|P|x":   1-copy circuit, probe P, x in {m0..m3, chi1, chi2, chi3}.
Cycle L2 (2-copy, length M2) and L1 (1-copy, length M1) from parametry.PARAMS (cykl2, cykl1).
Measurement circuits r = 0 .. M-1 with M = lcm(M2, M1): 9-tile t gets L2[(r + t) mod M2], 4-tile u gets
L1[(r + u) mod M1] -> every tile sees every cycle entry exactly M/M2 (resp. M/M1) times: the pooled data of every slot
type are averaged over the SAME tile population (balanced), so the ensemble rho (x) rho and the references see the same
mixture of tiles. Execution order: seeded random permutation of the M measurement circuits; read-out calibration
circuits at the start, 1/3, 2/3 and the end."""
import math
import numpy as np
from parameters import PARAMS

MEMBERS = ["m0", "m1", "m2", "m3"]


def cycle2():
    L = []
    C = PARAMS["cykl2"]
    for P in PARAMS["sondy"]:
        for w in PARAMS["warianty"]:
            L += [f"k2|{P}|{x}|{y}|{w}" for _ in range(C["cel"]["powt"]) for x in MEMBERS for y in MEMBERS]
            L += [f"k2|{P}|{r.replace(',', '|')}|{w}" for _ in range(C["ref_v0"]["powt"]) for r in C["ref_v0"]["pary"]]
            L += [f"k2|{P}|{r.replace(',', '|')}|{w}" for r, n in C["ref_f"]["pary"].items() for _ in range(n)]
    return L


def cycle1():
    L = []
    for P in PARAMS["sondy"]:
        b = PARAMS["cykl1"]
        L += [f"k1|{P}|{x}" for _ in range(b["czlony"]) for x in MEMBERS]
        L += [f"k1|{P}|{r}" for _ in range(b["ref"]) for r in PARAMS["ref1"]]
    return L


def slot_types():
    return sorted(set(cycle2())), sorted(set(cycle1()))


def parse(key):
    f = key.split("|")
    k = int(f[0][1])
    if k == 2:
        return dict(k=2, probe=f[1], states=f[2:4], flip=(f[4] == "f"))
    return dict(k=1, probe=f[1], states=f[2:3], flip=False)


def role(key):
    """'cel' (ensemble members) or 'ref' (reference states)."""
    return "cel" if all(s.startswith("m") for s in parse(key)["states"]) else "ref"


def build_design(n9, n4, shots):
    L2, L1 = cycle2(), cycle1()
    M2, M1 = len(L2), len(L1)
    M = M2 * M1 // math.gcd(M2, M1)
    meas = [dict(kind="pomiar", r=r, t9=[L2[(r + t) % M2] for t in range(n9)], t4=[L1[(r + u) % M1] for u in range(n4)])
            for r in range(M)]
    rng = np.random.default_rng(PARAMS["seed_kolejnosc"])
    order = rng.permutation(M).tolist()
    kal = PARAMS["kal_odczytu"]
    n_kal = len(kal)
    n_tot = M + n_kal
    kal_pos = set(np.linspace(0, n_tot - 1, n_kal).round().astype(int).tolist())
    circ, it, kk = [], iter(order), 0
    for c in range(n_tot):
        if c in kal_pos:
            circ.append(dict(kind="kal", k=kk, t9=[kal[(kk + t) % n_kal] for t in range(n9)],
                             t4=[kal[(kk + u) % n_kal][:4] for u in range(n4)]))
            kk += 1
        else:
            circ.append(meas[next(it)])
    return dict(n9=n9, n4=n4, shots=int(shots), M=M, M2=M2, M1=M1, L2=L2, L1=L1, n_circuits=len(circ), circuits=circ)


def shots_for_budget(n_circ, kons_max_s):
    from common import US_KONS, OVH
    s = (kons_max_s - OVH * n_circ) / (US_KONS * n_circ)
    return int(s // PARAMS["shots_krok"] * PARAMS["shots_krok"])


if __name__ == "__main__":
    import collections
    d = build_design(9, 5, 1)
    print(collections.Counter(d["L2"]).most_common(3))
    from collections import Counter
    print("M2", d["M2"], "M1", d["M1"], "M", d["M"], "obwodow", d["n_circuits"])
    c9 = Counter((t, k) for c in d["circuits"] if c["kind"] == "pomiar" for t, k in enumerate(c["t9"]))
    c4 = Counter((u, k) for c in d["circuits"] if c["kind"] == "pomiar" for u, k in enumerate(c["t4"]))
    # balance: every (tile, type) count = multiplicity of the type in the cycle x M / M_cycle
    m2 = Counter(d["L2"]); m1 = Counter(d["L1"])
    assert all(c9[(t, k)] == m2[k] * d["M"] // d["M2"] for t in range(9) for k in m2)
    assert all(c4[(u, k)] == m1[k] * d["M"] // d["M1"] for u in range(5) for k in m1)
    print("rownowaga OK;", dict(Counter(role(k) for k in d["L2"])), dict(Counter(role(k) for k in d["L1"])))
