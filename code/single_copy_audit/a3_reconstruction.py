import numpy as np, json
from recon import *
K = load_K()
# system check: ideal state via my POVM -> my inversion reproduces it exactly
r = ideal(); r16 = np.zeros((16, 16)); r16[np.ix_(CODE, CODE)] = r
f = np.real(np.einsum("sxij,ji->sx", POVM, r16)).reshape(-1)
rr = (np.einsum("pk,k->p", APINV, f) @ OPS.reshape(256, -1)).reshape(16, 16) / 16
print("samokontrola LS:", np.abs(rr - r16).max())
id_st = stats(r16)
print("idealny (p=0):", {k: round(v, 5) for k, v in id_st.items()})
p = 0.14
rp = (1 - p) * r16 + p * np.diag([1.0 if x in CODE else 0 for x in range(16)]) / 9
print("idealny p=0.14:", {k: round(v, 5) for k, v in stats(rp).items()})
print("control of rotation sign: U^dag Z U for X:", np.round(UQ["X"].conj().T @ np.diag([1, -1]) @ UQ["X"], 6).tolist(),
      " Y:", np.round(UQ["Y"].conj().T @ np.diag([1, -1]) @ UQ["Y"], 6).tolist())
e0, e1 = readout(K)
Ai = Ainv_from(e0, e1)
R = slot_rhos(K, Ai)
st = stats(mixture(R, p))
print("DATA, multiplicative mitigation (my):", {k: round(v, 5) for k, v in st.items()})
st0 = stats(mixture(slot_rhos(K, None), p))
print("DANE, BEZ mitygacji:", {k: round(v, 5) for k, v in st0.items()})
print("e0 max", e0.max().round(4), "e1 max", e1.max().round(4), "argmax e1", np.unravel_index(e1.argmax(), e1.shape))
json.dump(dict(mit=st, bez=st0, ideal_p=stats(rp)), open("data/a3_result.json", "w"), indent=1)
np.save("data/rho_bar_audit.npy", mixture(R, p))
