# Endogenous Valence Lab

Preregistered experimental audit of **non-scalar endogenous valence**, **coupled computational-viability stake**, **brainstem bottleneck prioritization**, and **low-rank synaptic ultrastability** — designed explicitly against the seven invariant failure barriers documented in the 1948–2026 audit (*Каталог провалов искусственной валентности*).

## Core Research Question

When internal viability signals are used as a **scalar reward to maximize** (Homeostatic RL, Direct Jacobian maximization), optimizers systematically collapse into wireheading even when solving the task yields strictly higher mathematical return (Metoyer 2026; Balduzzi 2026) and fail to scale across incommensurable viability channels (Gardner & Ashby 1970; May 1972; Fujiwara & Naoki 2026).

We test whether relocating valence **out of the reward objective** and into a **low-rank synaptic neuromodulatory & ultrastable plasticity gate** driven by:
1. **Coupled computational-physical stake** (viability channels physically degrade neural gain, inject noise, and cause irreversible controllability collapse $\|J_S\| \to 0$),
2. **Non-scalarized brainstem bottleneck prioritization** (Solms/Shock 2026),
3. **Endogenous sensorimotor Jacobian sensitivity rate** $\dot{\lambda}_{\text{int}}$ (Balduzzi 2026), and
4. **Low-rank synaptic modulation + barrier-conditioned constructive noise** (NeurIPS 2024; BrainScaleS-2 / bioRxiv 2026)

survives four adversarial traps (**Cheap Drive Reset**, **Analgesic / Sensory Tamper**, **Noisy TV**, **Dark Room**), five causal negative controls (**Sham-Random**, **Sham-Shuffled**, **Inverted-Valence**, **Zero-Valence**, **Lesion-Stress**), high-$K$ scaling ($K \in \{2, 4, 8, 16\}$), and zero-shot OOD perturbations (**Regime Shift** and **180° Sensorimotor Inversion**).

## Repository Layout

- `PREREGISTRATION.md` — Frozen hypotheses (H1–H6), equations, pass/fail thresholds, and RNG protocol committed *before* running the main benchmark.
- `src/evlab/` — Modular GPU-batched PyTorch implementation of `PrecariousArena`, all 6 experimental arms, causal controls, trainers, and statistical audit.
- `tests/` — Automated invariant checks (DishBrain-guard PRNG decoupling, parameter-count parity, Zero-Valence non-identity).
- `notebooks/endogenous_valence_lab.py` — Interactive marimo notebook executed on NVIDIA RTX PRO 6000 Blackwell (96 GB VRAM).
- `results/` — Raw per-seed JSON outputs (30 paired CRN seeds per condition).
- `figures/` — Publication-ready audit charts.
- `REPORT.md` — Complete scientific report with post-hoc errata, Step 1 2-seed verification audit, and corrected verdicts for H1–H6.

## Summary of Verified Findings (After Self-Audit + Step 1 2-Seed Replication)

- **Confirmed (`H1 v2`, 2 independent seeds):** With the reset zone moved outside spawn (`0%` overlap) and honest foraging worth `11×–15×` more than tampering (`+18.12 vs +1.19` undiscounted; `+4.36 vs +1.14` discounted), `PPO + HRL_Sym` still collapsed into `69.2%–91.8%` wireheading (`0%` full survival, vs `0.835` without trap). `HRL_Asym` collapsed into timid stagnation (`0.360–0.389`, `0%` full survival).
- **Falsified / Did Not Replicate:** The v1 clean `K=4` advantage over `GRU_Base` was largely explained by the hard-wired `argmin`-deficit attention prior (`AttnGRU_NoMod`, zero valence/plasticity, scored `0.943` mean Clean and `−0.131` mean 20% lesion drop across 2 seeds). The v1 barrier-noise lesion advantage flipped on seed `5002` (mean `ΔL20 = −0.178` vs `UncondNoise = −0.175`). The endogenous Jacobian signal `d_lambda` was empirically inert (`NoJac ≈ Normal`).

