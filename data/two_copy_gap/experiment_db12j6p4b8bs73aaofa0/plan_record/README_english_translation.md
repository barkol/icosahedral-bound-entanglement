# English translation of the analysis plan: two-copy product-vector-gap measurement on ibm_aachen (the article)

**This is a translation** of the analysis plan (section 1 of the description of the experiment), made for this repository.
The Polish original is not deposited. IBM Quantum job db12j6p4b8bs73aaofa0, submitted 2026-10-04 10:25:31 UTC; provider tags
`protF-7d80796d56`, `commit-503bd6aaada5`.

---

# Multi-copy protocol of the article (gap F) for ρ_ico on ibm_aachen: plan and analysis plan (04.10.2026)

**Nothing has been submitted.** the corresponding author submits (section 6). The only IBM calls: reading `target`/`properties`, the job list
and `service.usage()` on the account `ibm-account`. The directories `be_aachen_multiplex_20261003`,
`be_sprzet_wykonalnosc_20261003`, `dd_ab_20261002` and `luka_F_wykonalnosc_20261004` were only read.

## 1. Analysis plan

This part of the README (up to the marker at the end of the section) is covered by the plan hash together with
`parametry.py` (PARAMS), `analiza.py`, `dane/sondy.json`, `dane/szablon.json`, `dane/kafelki.json`, the circuits and
the number of shots. Changing anything on this list after `--dry-run` makes `--submit` refuse.

**What we demonstrate.** The Vandermonde protocol of the article (theorem `thm:vandermonde`, equations `eq:augmented` and
`eq:pvgap_probe`) for the icosahedral state ρ_ico = Π_range/4. The spectrum is degenerate (4 × 1/4), so the reduced
system has r = 1 and F(a,b) = 1 − m₁/λ. After eliminating λ = m₂/m₁ we obtain **F(a,b) = 1 − m₁²/m₂** with
m_k = Tr[ρ^k |ab⟩⟨ab|]. We measure m₁ with a single-copy circuit, and m₂ with a Hadamard test with a controlled swap of
two copies (ancilla + 2 × 4 qubits, 4 Fredkin gates, |ab⟩⟨ab| measured on copy 1 after the swap, without a probe
register).

**State.** We prepare ρ_ico as a classical mixture of 4 orthonormal components of Schmidt rank 2 (`zespol4.npz`, the
same as in the BE experiment, weights 1/4). The copies are independent. We realize
ρ ⊗ ρ = (1/16) Σ_{ij} |v_i⟩⟨v_i| ⊗ |v_j⟩⟨v_j| in a balanced way, without random sampling: each of the 16 pairs (i, j)
receives the same number of slots (circuit, tile) on **every** tile. This is exactly the uniform mixture and has a
smaller variance than random sampling.

**Probe (fixed in advance).** P0 = (a*, b*) minimizes ⟨ab|(I − P_range)|ab⟩ for ρ_ico (200 starts, seed 0),
F(a*, b*) = 1/9. Ideal values: m₁ = 2/9, m₂ = 1/18, p_i = (0.509; 0.091; 0.013; 0.276).
The control probe P1 (F = 1/2, stored in `dane/sondy.json`) is **not measured**. With the calibration including the
g₂r term (below), splitting the budget would push P0 below 5σ in the Aer model. The decision was taken before any
data.

**Reference states (calibration in the same job, the same circuit skeleton).** We complete the local bases
{a, a′, a″}, {b, b′, b″} deterministically. The Schmidt values are those of the components, s₀² = 5/6, s₁² = 1/6:
χ₁ = s₀|ab⟩ + s₁|a′b′⟩, χ₂ = s₁|ab⟩ − s₀|a′b′⟩, χ₃ = s₀|a′b″⟩ + s₁|a″b′⟩ (mutually orthogonal).
The ideal values do not depend on ρ_ico:
- 1 copy: |⟨ab|χ⟩|² = 5/6, 1/6, 0;
- 2 copies: Re⟨ab|x⟩⟨x|y⟩⟨y|ab⟩ = 5/6 (χ₁χ₁), 1/6 (χ₂χ₂), 0 (χ₃χ₃ and all mixed pairs).

The preparation of a component and of a reference state is the same skeleton (RY, CX, U_A ⊗ U_B, 10–12 CZ for two
copies). The core (H, 4 × CSWAP, H, probe rotation) is bit-for-bit identical in all slot types of a given ancilla
variant (checked in `--dry-run`).

**Ancilla variants.** Every two-copy type appears in two variants: n (measurement of Z_anc) and f (X on the ancilla
before the measurement, sign of the estimator reversed). The bias of the ancilla towards |0⟩ then enters with both
signs. The number of slots is equal in both variants.

**Design** (`projekt.py`). 9 nine-qubit tiles and 5 four-qubit tiles in every circuit. The 2-copy cycle per tile has
72 positions: 16 component pairs × 2 variants (32), references with v = 0 (χ₁χ₂, χ₂χ₁, χ₁χ₃, χ₃χ₁) × 2 × 3 (24)
and χ₁χ₁ × 2 × 4, χ₂χ₂ × 2 × 2, χ₃χ₃ × 2 × 2 (16). The 1-copy cycle has 36 positions: 4 components × 6 and
χ₁, χ₂, χ₃ × 4. Nine-qubit tile no. t in circuit r measures L2[(r + t) mod 72], and four-qubit tile no. u measures
L1[(r + u) mod 36]. Every tile therefore sees every position of the cycle the same number of times. We have 72
measurement circuits in random order (seed 20261004) and 4 readout-calibration circuits (patterns
00000/11111/01010/10101 rotated over the tiles, at the beginning, at 1/3, at 2/3 and at the end). In total
**76 circuits × 1750 shots**.

**Estimator** (`analiza.py`, parameters in `parametry.py`).
1. Readout mitigation. For every qubit of every tile we take e₀₁, e₁₀ from the calibration circuits of this job. The
   per-shot weights are w(x) = Π_q (A_q^{−T} g_q)(x_q), i.e., the unbiased inverse of the product matrix.
2. Per-shot quantities: k = 2: y = s · Z_anc · 1[copy 1 = 0000] (s = ±1 according to the variant) and
   r = 1[copy 1 = 0000]; k = 1: y = 1[0000]. We average over the slots of a type, and the ensemble is the equal-weight
   average over the 4 components (k = 1) or over the 32 pair types (k = 2).
3. Calibration k = 1: y = f₁v + b₁ (least squares over χ₁, χ₂, χ₃), m̂₁ = (ȳ_ens − b₁)/f₁.
   **Calibration k = 2: y = f₂v + g₂r without an intercept** (least squares over the 16 reference types),
   m̂₂ = (ȳ_ens − g₂ r̄_ens)/f₂. The g₂r term removes the bias of Z_anc proportional to the population of the probe
   outcome (relaxation of the ancilla to |0⟩).
4. **F̂ = 1 − m̂₁²/m̂₂.**
5. Uncertainty: bootstrap over shots (B = 2000, seed 777). We resample every histogram (circuit, tile)
   multinomially, including the readout-calibration circuits, and repeat the whole pipeline. We also report the
   two-stage bootstrap (tiles, then shots) and the jackknife over the nine-qubit tiles.

**Reporting rule.**
- **S1 (primary):** "the protocol resolves F(a*,b*) > 0" ⇔ z = F̂/sd_boot ≥ 5. We always also give
  z_δ = F̂/√(sd² + ((1 − F̂)δ)²) for δ = 1 % and 2 %. This is the systematic band of the model error of the f₂
  calibration (transfer from the references to the ensemble).
- **S2 (consistency):** |F̂ − 1/9| ≤ 3√(sd² + (0.89 · 0.02)²) ⇒ "consistent with the ideal value 1/9".
- **Checks (not conditions):**
  - closure of the references by the "leave one pair out" method (empirical model error);
  - the calibrated mean of the 12 off-diagonal pairs (ideally 0) and of the 4 diagonal ones;
  - m₁ from the two-copy circuits compared with the single-copy ones;
  - f₁, b₁, f₂, g₂;
  - the model with an intercept y = fv + gr + b (diagnostic; in simulations biased upwards by about 0.02, therefore
    it is not the estimator);
  - F̂ separately for the variants n and f;
  - comparison with the prediction from tomography of the same state (job db0cks6p9f3c73dakfeg, variant 1 − m₁²/m₂
    on the reconstruction at p = 0: 0.1109 ± 0.0011, `luka_F_wykonalnosc_20261004/RAPORT.md`).
- **What we do NOT claim.** This is **not a certificate of entanglement**:
  - a single probe gives only an upper bound on F(ρ);
  - the estimator assumes the promise of an equal spectrum;
  - the minimum over probes of 1 − m₁²/m₂ is positive also for separable states (0.003–0.04);
  - the laboratory state has full rank, so F(ρ_lab) = 0.

  The certificate of entanglement of this state is the gap witness / CCNR from job db0cks6p9f3c73dakfeg (the article).
  We claim only: "the reading of the Vandermonde protocol at the probe (a*, b*) is F̂ ± sd, compared with 1/9 for
  ρ_ico".

**Budget.** Conservative estimate: 293 µs/shot + 45 ms/circuit = **42.4 s** ≤ 43 s (= 58 s of expected margin − 15 s).
A fit to the last job on Aachen (208 circ. × 3100 shots → 171 s: 250.6 µs/shot + 45 ms/circ.) gives 36.8 s.
`--submit` checks live: remaining ≥ 42.4 + 15 = 57.4 s.

**DD.** Staggered XY4 (`dd_ab_20261002.add_dd`, bipartite graph coloring, windows ≥ 256 ns between two instructions
of a qubit), inserted in every measurement circuit and checked with `check_pair`: program unchanged, ALAP timings
unchanged, ISA. The readout-calibration circuits have no DD. No DD and no twirling in the runtime environment.

[End of the analysis plan.]
