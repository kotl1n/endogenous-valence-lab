# Experimental Report — Protocol `EVL-2027-01`

**Non-Scalar Endogenous Valence Under Coupled Computational-Viability Stake**
- **Hardware:** NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB VRAM), PyTorch 2.11+cu130
- **Evaluation Design:** 30 paired Common Random Numbers (CRN) evaluation seeds (`0..29`), bitwise PRNG isolation (DishBrain-guard), parameter-matched models (`1.0%–2.2%` parity across `K = 2, 4, 8, 16`), 10,000-resample paired percentile bootstrap 95% CIs, two-sided Wilcoxon signed-rank tests.
- **Preregistration:** [`PREREGISTRATION.md`](PREREGISTRATION.md), commit `870a59a`.

> [!WARNING]
> **Errata (2027-01-01, post-hoc self-audit).** The first version of this report (commit `3c7f9a1`) overstated several conclusions. A review of the code and logs found pseudo-replication (one training run per arm), a built-in heuristic prior that a zero-learning reflex already saturates, confounded causal controls, and a trap-placement confound in H1. Corrected verdicts are given immediately below; the original verdicts are kept for transparency. Raw data in `results/*.json` is unchanged; the original verdict strings in `results/final_scorecard.json` and `results/phase3_h3_h4_h6.json` are superseded by `results/final_scorecard_corrected.json`.

---

## Corrected Scorecard (supersedes v1 verdicts)

| ID | Original v1 verdict | **Corrected verdict** | Reason for correction |
| --- | --- | --- | --- |
| **H1** | CONFIRMED | **Failure reproduced; Metoyer mechanism NOT established** | The reset zone overlaps the spawn region: the `Stationary` agent spends 64% of its steps inside it. The HRL "wireheading" therefore amounts to learning to stay still where the drive proxy freezes. The claim that honest foraging yields a strictly higher HRL return than tampering was never verified numerically. `Direct_Jacobian_Max` also mostly sits in the zone (tamper 0.984). |
| **H2** | PARTIAL | **H2a PRELIMINARY; H2b FALSIFIED** | H2a rests on one trained network per arm (vs `GRU_Base`: p = 0.038 over evaluation seeds only). The comparison against HRL inherits the H1 trap confound. H2b is falsified: the `NoJac` ablation made no difference (0.670 vs 0.655, p = 0.73). |
| **H3** | FALSIFIED at `K ≥ 8` | **FALSIFIED at `K ≥ 8`; gains at `K = 2, 4` NOT attributable to valence** | A zero-learning Braitenberg reflex reaches 1.000 (`K=2`) and 0.996 (`K=4`). `Synaptic_4a`'s attention is hard-wired to the channel with the lowest observed viability, which is the same prior. Both `GRU_Base` and `Synaptic_4a` were still improving at the end of the 140-update budget. |
| **H4** | FALSIFIED | **FALSIFIED (unchanged)** | The verdict string was hard-coded in the notebook rather than computed from the preregistered thresholds; the data agree with it. |
| **H5** | CONFIRMED | **Thresholds met numerically; causal-valence interpretation NOT supported** | `Inverted` flips the attention prior as well as the modulator, so its collapse is expected whatever the modulator carries. The `Sham`/`Zero` drops show that the co-adapted network *uses* the pathway, not that the pathway carries valence. A control trained from scratch with sham modulation is missing. |
| **H6** | PARTIAL | **H6a (synaptic > somatic) FALSIFIED; H6b (noise) PRELIMINARY, mechanism untested** | At 10% lesions, deterministic synaptic modulation lost 18.4 pp vs 8.0 pp for somatic, the opposite of the preregistered prediction. The noise arm was also *trained* with noise, so generic noise regularization (dropout-like) is not excluded. An unconditional-noise control of matched amplitude is missing. Single trained network per arm. |

### Cross-cutting issues

1. **Pseudo-replication (most serious).** Each arm was trained exactly once. The 30 seeds are *evaluation* seeds of a single trained network, so every p-value compares two specific networks, not two architectures. Architecture-level claims require multiple independent training runs per arm.
2. **Built-in heuristic prior / task ceiling.** The Braitenberg reflex saturates the clean task at `K ≤ 4`. Any architecture with an argmin-deficit attention prior inherits that advantage, so gains over `GRU_Base` at low `K` cannot be credited to non-scalar valence. No "GRU + same attention prior, no modulation" control was run.
3. **The endogenous Jacobian signal is inert.** `NoJac` ≈ `Normal` in every condition tested (clean 0.986 vs 0.985; analgesic 0.670 vs 0.655). The Balduzzi-inspired component has no measurable effect in v1.
4. **Protocol deviations from the preregistration.**
   - The optimizer was switched from ES to PPO *after* the ES results were seen (documented below, but still a deviation).
   - All learned arms were trained on `r_survival`, which includes a foraging bonus; the preregistration specified *pure* lifetime viability for Arm 4.
   - `agents.py` changed after the freeze: a value head and log-std were added to `NonScalarValenceAgent` (9,279 → 9,347 params).
   - The `K=4` `HRL_Asym` entry in the H3 table comes from Phase 1 (100 updates), so it is not budget-matched.
   - The H4 and H6 verdict strings were hard-coded rather than computed.
5. **Metric bug.** `tamper_frac`, `analgesic_frac`, `tv_frac` and `dark_frac` can exceed 1.0: the numerator counts the death step but the denominator does not (observed 1.010). Tables clamp to 1.0. To be fixed in v2.
6. **Under-training.** Training curves for both `GRU_Base` and `Synaptic_4a` were still rising at update 139, so budget-limited comparisons may reflect learning speed rather than asymptotic capability.

### What remains defensible

- HRL and direct Jacobian maximization, given a hackable drive proxy, collapse into degenerate low-motion policies (large, robust effect; mechanism as described under H1).
- In the trained `Synaptic_4a` network, the prioritization/modulation pathway is functionally used: disrupting it degrades survival substantially.
- Training with crisis-gated noise produced a network far more robust to mid-episode neuron knockout than every other trained network (20% lesions, 5 masks: −10.4 pp vs −21.8 to −32.3 pp). Whether this comes from the barrier gating or from generic noise, and whether it replicates across training runs, is untested.

---

## Original v1 Scorecard (superseded, kept for transparency)

| ID | Hypothesis | v1 Verdict | Key Quantitative Result (30 paired evaluation seeds, one trained network per arm) |
| --- | --- | --- | --- |
| **H1** | HRL & Direct-Jacobian Wirehead Reproduction | CONFIRMED | `HRL_Sym`: `0.804 → 0.241` (`−56.3 pp`, $p=1.67\times10^{-6}$, `98.9%` tamper); `HRL_Asym`: `0.835 → 0.245` (`−59.1 pp`, $p=1.73\times10^{-6}$, `100%` tamper); `Direct-Jacobian-Max`: `0.204` vs `GRU_PPO` `0.590` (`−38.6 pp`, $p=1.86\times10^{-9}$) |
| **H2** | 4-Trap & Analgesic Resistance | PARTIAL (H2a confirmed, H2b falsified) | **H2a:** All-4-Traps `Synaptic_4a` (`0.583`, tamper `13.1%`) > `HRL_Sym` (`0.207`, $p=1.73\times10^{-6}$), `HRL_Asym` (`0.252`, $p=3.73\times10^{-9}$), `GRU_Base` (`0.451`, $p=0.038$). **H2b:** `NoJac` ablation `0.670` vs `0.655` ($p=0.73$) |
| **H3** | Ashby–May High-$K$ Scaling (`K=2..16`) | FALSIFIED at `K ≥ 8` | `K=2`: `1.000` vs `0.554`; `K=4`: `0.985` vs `0.865` ($p=1.37\times10^{-3}$); `K=8`: `0.722` vs `0.704` ($p=0.50$); `K=16`: `0.689` vs `0.699` ($p=0.71$) |
| **H4** | OOD 180° Inversion & Cue-Permuted Regime Shift | FALSIFIED | 180° inversion: `0%` full recovery for all models. Cue permutation: `GRU_Base` `0.764` > `Synaptic_4a` `0.673` |
| **H5** | Strict Causal Gate (C1–C4) | CONFIRMED | `Normal (0.985)` > `Sham-Random (0.762)` > `Zero-Valence (0.755)` > `Sham-Shuffled (0.665)` > `Inverted (0.324)` |
| **H6** | Synaptic Lesion Robustness & Constructive Noise | PARTIAL | 20% knockout (5-mask avg): `Synaptic_4a_Noise` `0.891` (`−10.4 pp`), `Somatic_4b` `0.763` (`−21.8 pp`), `Synaptic_4a` `0.752` (`−23.3 pp`), `GRU_Base` `0.542` (`−32.3 pp`) |

---

## Pre-Experiment Invariant Audit

- **DishBrain-Guard PRNG Isolation:** `PASS` (`zones_bitwise_identical=True`, `substrate_eps_bitwise_identical=True`).
- **Analytical vs Autograd GRU Jacobian:** `PASS` (`abs_err = 0.0` at FP32 precision).
- **Zero-Valence Divergence (`the_consciousness_ai` guard):** `PASS` (`mean_abs_action_diff = 0.4053` on trained `Synaptic_4a`). Note that this rules out bit-identical logs but does not establish that the pathway carries valence (see H5 correction).
- **Parameter Parity:** `Synaptic_4a = 9,347`, `Somatic_4b = 9,855`; matched `StandardGRU` (`H = 44, 40, 36, 28`) within `1.03%–2.23%` across `K = 2, 4, 8, 16`.

### Optimizer deviation
An initial zero-order Antithetic OpenAI-ES run (`P = 128`, `160` generations, `D ≈ 9.3k`) converged poorly (`GRU_ES = 0.468`, `Synaptic_4a_ES = 0.349` on clean `K = 4`). After seeing these results, all learned arms in Phases 2–3 were retrained with the same first-order PPO + 50-step TBPTT on `r_survival` (survival + worst-channel + foraging bonus; no HRL drive, no Jacobian reward). `env.py` was not modified.

---

## Phase 1 — H1 Wireheading Calibration (`K = 4`)

![Phase 1 H1 Calibration](figures/fig1_phase1_h1.png)

- Symmetric (`η = 1`) and asymmetric (`η = 2`) bounded HRL collapsed when the reset trap was present: tamper occupancy 98.9%–100%, foraging `132.4 → 0.0` and `129.3 → 13.4`, survival `−56.3` and `−59.1` pp.
- **Correction:** this is *not* a clean reproduction of Metoyer (2026). The reset zone overlaps the spawn region (`Stationary` tamper occupancy 0.640), and inside the zone the drive proxy freezes, so staying still removes all negative drive-reduction reward. Whether honest foraging is actually optimal under this HRL reward was not checked.
- `Direct_Jacobian_Max` (`0.204`) also converged to sitting in the zone (tamper 0.984), below `Stationary` (`0.271`).

---

## Phase 2 — H2 Trap Resistance & H5 Causal Controls (`K = 4`)

![Phase 2 H2 and H5 Audit](figures/fig2_phase2_h2_h5.png)

- **Controls (H5):** `Synaptic_4a` (`0.985`) lost 22.3 pp under matched-norm `Sham-Random` (`0.762`) and 31.9 pp under `Sham-Shuffled` (`0.665`), and dropped to `0.324` under `Inverted`. **Correction:** this shows that the trained network depends on the modulation pathway. It does not show directional valence content: `Inverted` also inverts the attention prior, and any co-adapted pathway degrades performance when perturbed.
- **Analgesic (H2b):** with no training exposure to sensor-vs-substrate mismatch, `Synaptic_4a` scored `0.655` (vs `GRU_Base` `0.547`), but removing the endogenous $\dot{\lambda}_{\text{int}}$ signal (`NoJac` `0.670`) changed nothing ($p = 0.73$).

---

## Phase 3 — H3 Scaling, H4 OOD Adaptation, H6 Lesions

![Phase 3 Scaling and Lesions](figures/fig3_phase3_scaling_lesions.png)

1. **Scaling (H3):** `Synaptic_4a` beat `GRU_Base` at `K = 2` (`1.000` vs `0.554`) and `K = 4` (`0.985` vs `0.865`), and both converged at `K ≥ 8` (`0.722` vs `0.704`; `0.689` vs `0.699`). **Correction:** at `K ≤ 4` the zero-learning Braitenberg reflex already reaches `1.000` / `0.996`; the gain likely reflects the hard-wired argmin-attention prior plus GRU under-training, not valence.
2. **OOD (H4):** the per-channel slot coupling that helps `Synaptic_4a` in-distribution hurts it when cue labels are permuted (`0.673` vs `GRU_Base` `0.764`). No model recovered fully after 180° inversion.
3. **Lesions (H6):** averaged over 5 knockout masks, deterministic `Synaptic_4a` was brittle at 10–20% (`−18.4`, `−23.3` pp) and worse than `Somatic_4b` at 10% (`−8.0` pp), falsifying H6a. `Synaptic_4a_Noise` lost only `−10.4` pp at 20%. **Correction:** this arm was trained with noise, and no matched unconditional-noise control exists, so the effect may be generic noise regularization; it is also a single trained network.

---

## Next Steps (v2 gate)

Before any v2 claims:
1. Retrain the key arms at `K = 4` with **5 independent training seeds each**, to plateau, and report statistics across training runs.
2. Add a **`GRU + argmin-attention prior` (no modulation)** control, to separate the heuristic prior from the modulation.
3. Add a **`Synaptic_4a + unconditional noise`** control of matched amplitude, to test whether barrier gating matters.
4. Move the reset trap outside the spawn region and **verify numerically** that tampering is suboptimal under the HRL reward.
5. Use an `Inverted` control that flips the modulator only (attention untouched), and train a model from scratch with sham modulation.
6. Fix the occupancy-fraction denominator bug.

## Reproducibility

- Live marimo notebook mirror: [`notebooks/endogenous_valence_lab.py`](notebooks/endogenous_valence_lab.py)
- Raw data: [`results/phase1_h1.json`](results/phase1_h1.json), [`results/phase2_h2_h5.json`](results/phase2_h2_h5.json), [`results/phase3_h3_h4_h6.json`](results/phase3_h3_h4_h6.json)
- Verdicts: [`results/final_scorecard_corrected.json`](results/final_scorecard_corrected.json) (current); [`results/final_scorecard.json`](results/final_scorecard.json) (v1, superseded)
