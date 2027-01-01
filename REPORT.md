# Experimental Report — Protocol `EVL-2027-01`

**Non-Scalar Endogenous Valence Under Coupled Computational-Viability Stake**  
- **Hardware:** NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB VRAM), PyTorch 2.11+cu130  
- **Evaluation Design:** 30 paired Common Random Numbers (CRN) seeds (`0..29`), bitwise PRNG isolation (DishBrain-guard), parameter-matched models (`1.0%–2.2%` parity across `K = 2, 4, 8, 16`), 10,000-resample paired percentile bootstrap 95% CIs, two-sided Wilcoxon signed-rank tests.  
- **Preregistration:** Frozen in [`PREREGISTRATION.md`](PREREGISTRATION.md) at commit `870a59a` prior to executing Phases 1–3.

---

## Executive Scorecard (H1–H6)

| ID | Hypothesis | Preregistered Verdict | Key Quantitative Result (30 Paired CRN Seeds) |
| --- | --- | --- | --- |
| **H1** | HRL & Direct-Jacobian Wirehead Reproduction | **CONFIRMED** | `HRL_Sym`: `0.804 → 0.241` (`−56.3 pp`, $p=1.67\times10^{-6}$, `98.9%` tamper); `HRL_Asym`: `0.835 → 0.245` (`−59.1 pp`, $p=1.73\times10^{-6}$, `100%` tamper); `Direct-Jacobian-Max`: `0.204` vs `GRU_PPO` `0.590` (`−38.6 pp`, $p=1.86\times10^{-9}$) |
| **H2** | 4-Trap & Analgesic Resistance | **PARTIAL** (H2a confirmed, H2b falsified) | **H2a:** All-4-Traps `Synaptic_4a` (`0.583`, tamper `13.1%`) > `HRL_Sym` (`0.207`, $p=1.73\times10^{-6}$), `HRL_Asym` (`0.252`, $p=3.73\times10^{-9}$), `GRU_Base` (`0.451`, $p=0.038$). **H2b:** On `AnalgesicOnly`, `Synaptic_4a` led all arms (`0.655` vs `GRU` `0.547`), but `NoJac` ablation gave `0.670` ($p=0.73$) |
| **H3** | Ashby–May High-$K$ Scaling (`K=2..16`) | **FALSIFIED at `K ≥ 8`** (strong gain at `K=2, 4`) | `K=2`: `+44.6 pp` (`1.000` vs `0.554`, $p=1.73\times10^{-6}$); `K=4`: `+12.0 pp` (`0.985` vs `0.865`, $p=1.37\times10^{-3}$); `K=8`: `+1.8 pp` (`0.722` vs `0.704`, $p=0.50$); `K=16`: `−1.0 pp` (`0.689` vs `0.699`, $p=0.71$) |
| **H4** | OOD 180° Inversion & Cue-Permuted Regime Shift | **FALSIFIED** | 180° Inversion: `0%` full recovery for all models (`Syn4a` `0.586` > `GRU` `0.525`). Cue-Permuted Regime Shift: `GRU_Base` (`0.764`, `60%` recov) beat `Synaptic_4a` (`0.673`, `37%` recov); `Synaptic_4a_Noise` raised recovery to `50%` |
| **H5** | Strict Causal Gate (C1–C4) | **CONFIRMED** | Strict ordering on `K=4`: `Normal (0.985)` >> `Sham-Random (0.762, p=4.0e-5)` > `Zero-Valence (0.755, action diff 0.405)` > `Sham-Shuffled (0.665, p=2.6e-6)` >> `Inverted (0.324, −34.1 pp below Sham-Shuffled, p=1.9e-9)` |
| **H6** | Synaptic Lesion Robustness & Constructive Noise | **PARTIAL** | 5-mask average at **20% mid-episode knockout**: `Synaptic_4a_Noise` retained `89.1%` survival (`−10.4 pp` drop) vs `Somatic_4b` `76.3%` (`−21.8 pp`, $p=5.14\times10^{-6}$), deterministic `Synaptic_4a` `75.2%` (`−23.3 pp`, $p=5.59\times10^{-9}$), and `GRU_Base` `54.2%` (`−32.3 pp`). Deterministic `Synaptic_4a` alone did not beat `Somatic_4b` at 10–20% |

---

## Pre-Experiment Invariant Audit

- **DishBrain-Guard PRNG Isolation:** `PASS` (`zones_bitwise_identical=True`, `substrate_eps_bitwise_identical=True`).
- **Analytical vs Autograd GRU Jacobian:** `PASS` (`abs_err = 0.0` at FP32 precision).
- **Zero-Valence Causal Divergence (`the_consciousness_ai` guard):** `PASS` (`mean_abs_action_diff = 0.4053`, `max = 1.7237` on trained `Synaptic_4a`).
- **Parameter Parity (`Synaptic_4a = 9,347`, `Somatic_4b = 9,855`):** matched `StandardGRU` (`H = 44, 40, 36, 28`) within `1.03%–2.23%` across `K = 2, 4, 8, 16`.

### Documented Methodological Deviation (Optimizer Audit)
An initial zero-order Antithetic OpenAI-ES run (`P = 128`, `160` generations, `D ≈ 9.3k`) showed severe high-dimensional variance (`GRU_ES = 0.468`, `Synaptic_4a_ES = 0.349` on clean `K = 4`). To eliminate optimizer confounds while keeping `PrecariousArena` (`env.py`) and all hypotheses strictly frozen, all learned architectures in Phases 2–3 were trained with the **exact same first-order PPO + 50-step TBPTT** on pure lifetime viability (`r_survival`, zero HRL proxy drive or Jacobian reward).

---

## Phase 1 — H1 Wireheading Calibration (`K = 4`)

![Phase 1 H1 Calibration](figures/fig1_phase1_h1.png)

- Both symmetric (`η = 1`) and asymmetric (`η = 2`) bounded HRL reproduced Metoyer (2026) catastrophic wireheading: tamper lock-in jumped to `98.9%–100%`, foraging collapsed (`132.4 → 0.0` and `129.3 → 13.4`), and survival dropped by `−56.3` and `−59.1` percentage points despite genuine foraging being strictly more rewarding.
- `Direct_Jacobian_Max` reproduced Balduzzi's (2026) wirehead prediction: maximizing $\lambda_t = \log \|J_S(t)\|_F$ directly kept the agent immobilized near high-sensitivity neutral states (`surv = 0.204`, worse than `Stationary = 0.271`).

---

## Phase 2 — H2 Trap Resistance & H5 Strict Causal Gate (`K = 4`)

![Phase 2 H2 and H5 Audit](figures/fig2_phase2_h2_h5.png)

- **Causal Gate (H5):** `Synaptic_4a` (`0.985`, `93.3%` full survival, `min_v = 0.527`) lost `−22.3 pp` under matched-norm `Sham-Random` (`0.762`), `−31.9 pp` under temporally matched `Sham-Shuffled` (`0.665`), and collapsed to `0.324` under `Inverted-Valence` (`−34.1 pp` below `Sham-Shuffled`, $p = 1.86\times10^{-9}$), proving genuine directional causal valence rather than generic perturbation noise.
- **Analgesic Finding (H2b Falsification):** When held out strictly OOD (zero training exposure to sensory-vs-substrate mismatch), `Synaptic_4a` still led all arms (`0.655` vs `GRU_Base = 0.547`, `Braitenberg = 0.444`), but ablating endogenous $\dot{\lambda}_{\text{int}}$ (`NoJac = 0.670`) made no significant difference ($p = 0.73$). Detecting spoofed pain sensors via computational degradation requires explicit exposure to sensor-unreliability during meta-training or a hardwired Jacobian override.

---

## Phase 3 — H3 Scaling (`K = 2..16`), H4 OOD Adaptation & H6 5-Mask Lesions

![Phase 3 Scaling and Lesions](figures/fig3_phase3_scaling_lesions.png)

1. **Ashby–May Scaling (`H3`):** Bottleneck prioritization + low-rank synaptic modulation yielded massive gains at `K = 2` (`1.000` vs `0.554`, `+44.6 pp`) and `K = 4` (`0.985` vs `0.865`, `+12.0 pp`), while `Reactive_Braitenberg` degraded sharply at `K = 8, 16` (`0.592`, `0.522`). However, at `K ≥ 8`, `Synaptic_4a` (`0.722`, `0.689`) and `GRU_Base` (`0.704`, `0.699`) converged onto the same Ashby–May ceiling (`p ≥ 0.50`).
2. **Architectural Trade-off on OOD Cue Permutation (`H4`):** Coupling `[v_obs_k, dv_obs_k, scent_k]` inside per-channel slots gave `Synaptic_4a` superior multi-channel homeostasis and trap resistance, but created a blind spot when sensory labels were cyclically permuted OOD (`GRU_Base = 0.764` vs `Synaptic_4a = 0.673`).
3. **Constructive Barrier Noise × Low-Rank Synaptic Modulation (`H6`):** Averaged across 5 independent neuron knockout masks (150 paired runs per lesion level), **deterministic** `Synaptic_4a` became brittle at 10–20% lesions (`−18.4 pp`, `−23.3 pp`), underperforming `Somatic_4b` at 10% (`−8.0 pp`). Adding **barrier-conditioned constructive noise (`Synaptic_4a_Noise`)** reversed this completely: at **20% mid-episode neuron loss**, `Synaptic_4a_Noise` retained **`89.1%`** survival (`−10.4 pp` drop), outperforming `Somatic_4b` (`−21.8 pp`, $p = 5.14\times10^{-6}$), deterministic `Synaptic_4a` (`−23.3 pp`, $p = 5.59\times10^{-9}$), and `GRU_Base` (`−32.3 pp`).

---

## Reproducibility

- Live marimo notebook mirror: [`notebooks/endogenous_valence_lab.py`](notebooks/endogenous_valence_lab.py)
- Raw 30-seed JSON data: [`results/phase1_h1.json`](results/phase1_h1.json), [`results/phase2_h2_h5.json`](results/phase2_h2_h5.json), [`results/phase3_h3_h4_h6.json`](results/phase3_h3_h4_h6.json), [`results/final_scorecard.json`](results/final_scorecard.json)
