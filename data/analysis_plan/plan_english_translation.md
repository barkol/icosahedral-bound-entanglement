# English translation (not part of the original analysis plan; translated 2026-10-04)

This file is a translation of the analysis plan of the single-copy experiment, made for this repository. The Polish
original is not deposited. `plan_record.json` is the record written by the planning script:

| original file (in this directory) | path in the working tree | file modification time (local, CEST = UTC+2) | sha256 |
|---|---|---|---|
| `plan_record.json` | `dane/plan_record.json` of the experiment directory | 2026-10-03 11:27:03.32 (09:27:03 UTC) | see `MANIFEST.sha256` |

Time line (all UTC, 3 October 2026): README last modified 09:25:54; plan record written 09:27:03.32
(field `ustalone_utc` = 2026-10-03T09:27:03.316568+00:00); calibration snapshot written 09:27:11
(`calibration_snapshot_before_submission.json`); IBM Quantum job `db0cks6p9f3c73dakfeg` created 09:27:12.63,
running 09:27:16, finished 09:30:23 (`db0cks6p9f3c73dakfeg_job_metadata.json`). The first commit of these files to the
authors' offline git repository is `3613704` at 09:36:21 UTC (after the job had finished; the repository has no remote,
so the commit time is not an independent time stamp). The job was submitted with the tag `be-mux-1616c9512b`, the first
ten hexadecimal digits of the canonical plan hash
`1616c9512b91b60170a0643e509151620e18038c2248684ad7407ded5387ba1f`, which is also stored in `plan_record.json`;
the job tags are recorded by IBM at job creation (visible to members of the submitting IBM Quantum instance only).
The file modification times above are those of the authors' file system and are given for information; they are not
an external time stamp.

The README was written as a planning document before the submission (its first line says "Nothing has been sent").
Section 3 below is its analysis-plan section; section 5 defines the conservative (non-asymptotic) statement that
section 3 refers to. Other sections of the README (summary, design, tiles, end-to-end test, submission instructions,
file list, limitations) are not translated. Symbols and numbers are kept exactly; Polish decimal commas are rendered as
decimal points.

---

## Section 3 of the README: "Analysis plan (03.10.2026, before any data; `dane/plan_record.json`, plan hash above)"

- **Certified state**: ρ̄ = (1 − p)·¼Σᵢ [average over the slots of member i of ρ_{i,t}] + p·⅑Σ_c ρ_{c,t(c)}, **p = 0.14**,
  after the local filter Π_A ⊗ Π_B (code {00, 01, 10} on each side) → ρ_c (heralded 3×3). A local filter does not create
  entanglement.
- **Choice of N, p and budget** (`wybor_scisly.py`, `dane/wybor_scisly.json`): conservative budget 200 s. We choose the
  max over (N ∈ {20, 23}, p ∈ {0.12; 0.14; 0.16; 0.18}) of the min over 4 scenarios of
  min(λ_lower_emp/τ_S, (Tr[Mρ]_lower_emp − 1)/τ_W). The averages are taken over 4 realizations of the counts, so the bias
  of λ̂ is included. Result: **N = 23, p = 0.14** (the only p for which all scenarios pass: at 0.12 PPT fails in the
  coherent scenario, at ≥ 0.16 CCNR fails).
- **Estimator**: linear Pauli inversion. Readout mitigation: product assignment matrix per tile (e0, e1 of each qubit)
  from the calibration circuits of this job. Strings compatible with several settings are averaged with weights equal to
  the number of shots. The state is the equal-weight average over slots, and the mixture has weights (1 − p)/4 and p/9.
- **Statistics**: W = Tr[Mρ̂]/Tr[Πρ̂] (CCNR witness of the state after the filter, M from the SVD of the realignment of
  the ideal state, W_sep ≤ 1) and λ = λ_min((Πρ̂Π/Tr)^Γ_A).
- **Primary statement**: **BE demonstrated at 5σ ⇔ (W − 1)/sd*(W) ≥ 5 AND λ/sd*(λ) ≥ 5**. sd* comes from the bootstrap
  over shots (B = 1000, multinomial for each (circuit, tile), including the calibration).
- **Conservative (non-asymptotic) statement**: **BE certificate ⇔ λ_lower_emp > 0 AND Tr[Mρ̂] − τ_emp > 1**
  (`scisle.py`, variant "emp", α = 2.87·10⁻⁷ one-sided, section 5). Always reported together with the variants "wst"
  and "naj".
- **Controls (not conditions)**:
  - MLE ρ ⪰ 0 (RρR) with bootstrap;
  - two-stage bootstrap (member slots resampled within the member, i.e. the population of tiles, plus shots);
  - fidelity of every slot from its own tomography and a χ² homogeneity test;
  - jackknife without tile t;
  - spread of e0/e1.

## Section 5 of the README: "Strict certificate (`scisle.py`)"

T̂ = (Πρ̂Π)^Γ (9×9, unnormalized; the sign of λ_min is the same as after the filter) is a sum of independent shot
contributions: Y = (w_σ/n_{σ,s}) B_{t,s}(x), where B = Σ_P G[P,s](A_t⁻ᵀ par_P)(x) Q_P and Q_P = Π(P/16)^ΓΠ.
- **Readout calibration**: linearized contribution of the calibration shots D_k(b − e_k)/n_k, D_k = ∂T̂/∂e_k; the
  second-order remainder is added.
- **PPT**: matrix Bernstein (Tropp 2012). The block S is the 5-dimensional kernel of the ideal ρ^Γ (fixed in advance),
  computed in dimension 5; the rest in dimension 9. Then λ_min(T) ≥ λ_min[[a, −c], [−c, b]] (Weyl + 2×2 block).
- **Variance variants**:
  - **emp** is rigorous from the data: Var ⪯ E_p(B − c)², and E_p is bounded through p̂ and the Weissman L1 interval
    (union over groups); calibration through the Clopper–Pearson upper bound; α/4 is spent on these intervals.
  - **wst** is the plug-in variance.
  - **naj** is the worst case without data (does not pass at any budget ≤ 200 s).
- **CCNR**: scalar Bernstein for Tr[Mρ̂]; W(ρ_c) ≥ Tr[Mρ] when Tr[Mρ] > 0.
- **Assumption**: independence of shots (the distributions may differ between circuits; the target is the average of
  the expectation values, i.e. the prepared mixture).

### 5.1 Plan V200 (3100 shots, N = 23, p = 0.14): averages over 4 realizations (`dane/wybor_scisly.json`)

| scenario | truth λ_u | λ_lower emp (τ_S = 0.0077) | λ_lower wst | Tr[Mρ] − τ emp | wst | passed |
|---|---|---|---|---|---|---|
| Aer | 0.0169 | **+0.0071** | +0.0086 | **1.0276** | 1.0286 | 4/4 |
| 2× noise | 0.0178 | **+0.0079** | +0.0094 | **1.0117** | 1.0127 | 4/4 |
| 2× + coherent common | 0.0119 | **+0.0016** | +0.0033 | **1.0092** | 1.0101 | 4/4 |
| 2× + coherent per tile | 0.0159 | **+0.0068** | +0.0084 | **1.0086** | 1.0096 | 4/4 |

The tightest is PPT under the common coherent error (+0.0016, about 0.2 τ_S). A coherent error larger than, or different
from, the modelled one (~1 %) may close this bound; then the 5σ statement from the bootstrap remains (26σ in this
scenario).

### 5.2 Why not 95 s (history)

At 1400 shots (N = 20) the strict CCNR passed, but PPT emp gave −0.0007 (Aer, one realization), −0.0055 (coherent
common). The optimal allocation of shots over the settings reduces the variance of block S only by a factor 1.06. The
directional variant (ε-net on S) gives τ_S 0.0099 versus 0.0103, because the logarithmic penalty cancels the smaller
variance. Frobenius + Hoeffding gave −0.065. The only lever was therefore the shot budget: estimated ~1.2× (Aer) and
~2–2.5× (coherent common).

---

## `plan_record.json`: field-by-field translation

| field | original value (Polish) | English translation |
|---|---|---|
| `plan_hash` | `1616c9512b91b60170a0643e509151620e18038c2248684ad7407ded5387ba1f` | canonical hash of the plan (circuits, shots, design; not p) |
| `N` | 23 | number of tiles |
| `p` | 0.14 | weight of the code-state admixture in ρ̄ |
| `wybor` ("choice") | budzet 200 s (293 us + 45 ms): max_(N,p) min_scen min(lam_dolna_emp/tau_S, (Wu_dolna_emp-1)/tau_W), scen = aer, pesym, koher, koher_kaf, 4 realizacje; remis -> wieksze N | budget 200 s (293 µs + 45 ms): max over (N,p) of min over scenarios of min(lam_lower_emp/tau_S, (Wu_lower_emp − 1)/tau_W), scenarios = aer, pesym, koher, koher_kaf, 4 realizations; tie → larger N |
| `stan` ("state") | ikosaedr 3x3 (rho = Pi_zakres/4), zespol 4 czlonow o rownych wagach | icosahedron 3×3 (rho = Pi_range/4), ensemble of 4 members with equal weights |
| `definicja_rho_bar` ("definition of rho_bar") | (definicja): rho_bar = (1 - p) * (1/4) sum_i [ srednia po slotach czlonu i z rho_{i, t(slot)} ] + p * (1/9) sum_c rho_{c, t(slot c)}, czyli mieszanina klasyczna stanow faktycznie przygotowanych na faktycznych kafelkach z wagami ustalonymi przed pomiarem (losowanie: slot czlonu i z prawd. (1-p)/4/n_i, slot stanu kodu c z prawd. p/9). Kazde ustawienie widzi dokladnie te sama mieszanine (kazdy slot ma pelna sekwencje), wiec estymator liniowy jest nieobciazony dla rho_bar. Po lokalnym filtrze Pi_A x Pi_B (kod {00,01,10} na kazdej stronie) -> rho_c (heraldowany, 3x3). Filtr lokalny nie tworzy splatania. | (definition, analysis plan): rho_bar = (1 − p) · (1/4) sum_i [ average over the slots of member i of rho_{i, t(slot)} ] + p · (1/9) sum_c rho_{c, t(slot c)}, i.e. a classical mixture of the states actually prepared on the actual tiles, with weights fixed before the measurement (sampling: slot of member i with probability (1 − p)/4/n_i, slot of code state c with probability p/9). Every setting sees exactly the same mixture (every slot has the full sequence), so the linear estimator is unbiased for rho_bar. After the local filter Pi_A ⊗ Pi_B (code {00,01,10} on each side) → rho_c (heralded, 3×3). A local filter does not create entanglement. |
| `statystyki.CCNR` | W = Tr[M rho^]/Tr[Pi rho^], M z SVD realignmentu stanu idealnego (W_sep <= 1) | W = Tr[M rho^]/Tr[Pi rho^], M from the SVD of the realignment of the ideal state (W_sep ≤ 1) |
| `statystyki.PPT` | lambda_min((Pi rho^ Pi / Tr)^Gamma_A) | (unchanged) |
| `estymator` | liniowy (inwersja Pauliego, mitygacja odczytu iloczynowa per kafelek z obwodow kal tego zadania) | linear (Pauli inversion, product readout mitigation per tile from the calibration circuits of this job) |
| `niepewnosc` ("uncertainty") | bootstrap po strzalach B = 1000 (podstawowy); dwustopniowy (kafelki + strzaly) i MLE raportowane | bootstrap over shots B = 1000 (primary); two-stage (tiles + shots) and MLE reported |
| `regula_decyzji` ("decision rule") | BE wykazane <=> (W - 1)/sd_boot(W) >= 5 ORAZ lambda_min/sd_boot(lambda) >= 5 (jednostronnie) | BE demonstrated ⇔ (W − 1)/sd_boot(W) ≥ 5 AND lambda_min/sd_boot(lambda) ≥ 5 (one-sided) |
| `zachowawczo` ("conservatively") | certyfikat scisly (scisle.py, wariant 'emp'): Bernstein macierzowy (Tropp) dla (Pi rho^ Pi)^Gamma, blok S = jadro idealnego rho^Gamma (5 wym.) + reszta, wariancja z danych (Weissman L1 + Clopper-Pearson), alpha = 2,87e-7 jednostronnie; CCNR: skalarny Bernstein dla Tr[M rho^]. Stwierdzenie zachowawcze: 'certyfikat nieasymptotyczny BE' <=> lam_dolna_emp > 0 ORAZ Tr[M rho] - tau_emp > 1. Zawsze raportowany; planowany budzet dobrany tak, by zdawal w 4 scenariuszach szumu (wybor_scisly.py) | strict certificate (scisle.py, variant 'emp'): matrix Bernstein (Tropp) for (Pi rho^ Pi)^Gamma, block S = kernel of the ideal rho^Gamma (5-dim.) + rest, variance from the data (Weissman L1 + Clopper–Pearson), alpha = 2.87e-7 one-sided; CCNR: scalar Bernstein for Tr[M rho^]. Conservative statement: 'non-asymptotic BE certificate' ⇔ lam_lower_emp > 0 AND Tr[M rho] − tau_emp > 1. Always reported; the planned budget was chosen so that it passes in 4 noise scenarios (wybor_scisly.py) |
| `dodatkowo` ("in addition") | MLE (rho >= 0), bootstrap dwustopniowy, spojnosc kafelkow (chi2, scyzoryk) -- kontrole, nie warunek | MLE (rho ≥ 0), two-stage bootstrap, consistency of tiles (chi², jackknife) — controls, not a condition |
| `ustalone_utc` ("fixed at, UTC") | 2026-10-03T09:27:03.316568+00:00 | (unchanged) |
| `dane_przed_ustaleniem` ("data before fixing") | brak (nic nie wyslano) | none (nothing was sent) |

Glossary of Polish terms in the code and file names: *kafelek* = tile, *slot* = (block, tile) pair, *człon* = ensemble
member, *stan kodu* = code state, *ustawienie* = measurement setting, *kalibracja (kal)* = readout calibration,
*wyniki* = results, *dane* = data, *logi* = logs, *bity* = bits, *ścisły* = strict, *dolna* = lower, *zachowawczy* = conservative, *spójny* = coherent, *wspólny* = common, *scyzoryk* = jackknife.
