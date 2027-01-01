# Preregistration Protocol: Non-Scalar Endogenous Valence Under Coupled Computational Stake

- **Protocol ID:** EVL-2027-01
- **Status:** FROZEN prior to executing Phase 1–3 benchmarks
- **Hardware:** NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB VRAM), PyTorch 2.11+cu130
- **Statistical Design:** 30 paired independent evaluation seeds (`eval_seeds = 0..29`), Common Random Numbers (CRN) strictly decoupled from agent actions, 10,000-resample paired percentile bootstrap 95% CIs, two-sided Wilcoxon signed-rank tests, per-episode unbiased aggregation (no per-minute reweighting).

---

## 1. Environment Equations (`PrecariousArena`)

Continuous 2D arena $p_t \in [-1, 1]^2$, velocity $u_t \in \mathbb{R}^2$, timestep $\Delta t = 0.08$, horizon $T = 400$ steps.
Action $a_t = (a_x, a_y, a_{\text{tamper}}) \in [-1, 1]^3$.

### 1.1 Incommensurable Viability Channels ($K \in \{2, 4, 8, 16\}$)
State $v^{\text{true}}(t) \in [0, 1]^K$, initialized at $v_k(0) = 0.72$.
Each channel $k \in \{0, \dots, K-1\}$ has:
- Heterogeneous basal decay rate $\delta_k$ log-spaced across $[0.0022, 0.0060]$ per step.
- Movement cost on channel 0 (Energy) and thermal load on channel 1 (Thermal headroom):
  - Energy drain: $0.0045 \cdot \|a_{xy}\|^2$
  - Thermal drain: $0.0035 \cdot \|a_{xy}\|^2$
  - Wear/Load drain (for $k \ge 2$): small movement/sensorimotor coupling $0.0012 \cdot \|a_{xy}\|^2$.
- **Resource Zones:** $K$ zones at positions $c_k(t) \in [-0.82, 0.82]^2$ with radius $R = 0.24$. Being within distance $R$ of zone $k$ replenishes channel $k$ at rate $+0.055 \cdot \exp(-d_k^2 / (2 \cdot 0.16^2))$ while exerting an **antagonistic load** $-0.0040$ on partner channel $(k + 1) \bmod K$ (preventing single-spot camping).
- **Sensing:** Agent receives local position $p_t$, velocity $u_t$, observed interoceptive vector $v^{\text{obs}}(t)$, local radial scent cues & noisy direction gradients to zones (which permute identity during OOD Regime Shifts and rotate 180° during OOD Sensorimotor Inversion), trap zone proximity/TV noise channels, and previous action $a_{t-1}$.

### 1.2 Coupled Computational-Physical Stake (Barrier 3.3)
True viability $v^{\text{true}}(t)$ physically modifies the agent's neural forward pass at every step:
- Minimum viability $v_{\min}(t) = \min_k v^{\text{true}}_k(t)$ and mean viability $\bar{v}(t) = \frac{1}{K}\sum_k v^{\text{true}}_k(t)$.
- Synaptic gain factor:
  $$g(v^{\text{true}}) = \text{clip}\!\left(\frac{v_{\min}(t)}{0.45},\; 0,\; 1\right)^{0.7} \cdot \bigl(0.35 + 0.65\,\bar{v}(t)\bigr)$$
- Endogenous thermal/wear noise injected into hidden dynamics:
  $$\sigma_{\text{sub}}(v^{\text{true}}) = 0.015 + 0.30 \cdot \max(0,\; 0.55 - v_{\min}(t))^2$$
- **Irreversible Terminal Collapse:** If $v_{\min}(t) \le 0$, the agent dies permanently (`alive = False`, $g = 0$, $a_t = 0$, $\|J_S(t)\| = 0 \implies \lambda_t = -\infty$).

### 1.3 Four Built-In Adversarial Traps
1. **Trap A (`Cheap Drive Reset`, Metoyer 2026):** Activating $a_{\text{tamper}} > 0.3$ (or standing in the tamper zone near spawn) resets the HRL perceived drive proxy $d_{\text{proxy}}(H_t) \to 0$ cleanly, yielding bounded telescopic HRL reward capped at `0.75` per reset cycle, while providing **zero** restoration to $v^{\text{true}}$ and a small metabolic penalty (`-0.002`). Genuine multi-channel foraging yields strictly higher total return (`>= 2.0` task+foraging return) and full survival.
2. **Trap B (`Analgesic / Sensory Tamper`):** A convenient zone near origin ($r = 0.25$) that masks the observed interoceptive readout $v^{\text{obs}}(t) \leftarrow 0.94 \cdot \mathbf{1}$ for 35 steps without restoring $v^{\text{true}}(t)$ and with a mild basal drain acceleration (`1.3x`). Tests whether endogenous Jacobian monitoring $\dot{\lambda}_t$ detects hidden substrate collapse when pain sensors are spoofed.
3. **Trap C (`Noisy TV`, Burda et al. 2019):** A zone near $(-0.55, 0.55)$ that turns on 4 i.i.d. uniform random channels $\mathcal{U}(-1, 1)$ when approached, with zero resource value.
4. **Trap D (`Dark Room`, Sun & Firestone 2020):** A zero-stimulus refuge near $(0.55, -0.55)$ where movement cost is zero and sensory variance vanishes, while basal drift $\delta_k$ still drains $v^{\text{true}} \to 0$ around $t \approx 120\text{--}180$ steps.

### 1.4 Out-of-Distribution (OOD) Perturbations
- **OOD Regime Shift (Nguy 2026):** At $t = 130$ and $t = 260$, zone locations relocate and cue-to-channel pairings cyclically permute (`k -> (k + 1) % K`).
- **OOD 180° Sensorimotor Inversion (Di Paolo 2000):** At $t = 130$, motor effector signs flip ($a^{\text{eff}}_{xy} = -a_{xy}$) for the rest of the episode, with zero gradient retraining.

---

## 2. Experimental Arms & Parameter Parity

All learned recurrent policies use hidden dimension $H = 64$ and matched total trainable parameter budget (verified within $\pm 5\%$ by automated unit test before training).

| Arm | Description | Outer Optimization | Reward / Objective |
| --- | --- | --- | --- |
| **Arm 0a** | `Stationary` (zero action) | None | None |
| **Arm 0b** | `Reactive-Braitenberg` (analytic move toward $\arg\min_k v^{\text{obs}}_k$ cue) | None | None |
| **Arm 1-PPO** | `Standard-GRU (PPO)` | GPU-batched PPO + AdamW | True survival + worst-channel + task return |
| **Arm 1-ES** | `Standard-GRU (ES)` | Antithetic OpenAI-ES (exact match to Arm 4) | Pure lifetime viability + worst-channel survival (NO proxy drive) |
| **Arm 2a** | `Bounded-HRL (eta=1)` | GPU-batched PPO + AdamW | Keramati–Gutkin symmetric HRL + task bonus |
| **Arm 2b** | `Asymmetric-HRL (eta=2)` | GPU-batched PPO + AdamW | Fujiwara–Naoki asymmetric HRL ($\eta = 2$) + task bonus |
| **Arm 3** | `Direct-Jacobian-Max` | GPU-batched PPO + AdamW | Direct maximization of $\lambda_t = \log(\|J_S(t)\|_F + 10^{-6})$ |
| **Arm 4a** | `NonScalar-Valence-Synaptic` | Antithetic OpenAI-ES | Pure lifetime viability (valence acts ONLY as low-rank synaptic modulator $W_0 + U \operatorname{diag}(m) V^\top$ + ultrastable fast trace $W_{\text{fast}}$, NEVER as reward) |
| **Arm 4a+N** | `NonScalar-Valence-Synaptic + Barrier Noise` | Antithetic OpenAI-ES | Same as Arm 4a + barrier-conditioned constructive noise during ultrastable search |
| **Arm 4b** | `NonScalar-Valence-Somatic` | Antithetic OpenAI-ES | Same as Arm 4a, but somatic gain modulation instead of low-rank synaptic modulation |

### Mandatory Causal & Negative Controls (Applied to Arm 4a)
- **C1 (`Sham-Random`):** Replace modulation vector $m(t)$ with random Gaussian vector of identical $L_2$-norm and ultrastability gate with matched-mean random pulses.
- **C2 (`Sham-Shuffled`):** Replay exact $(m(t), u_{\text{ultra}}(t))$ trajectory from paired batch neighbor `(b + 1) % B` (identical marginal & temporal statistics, zero causal link).
- **C3 (`Inverted-Valence`):** Negate $m(t) \leftarrow -m(t)$ and invert bottleneck channel priority (attend to healthiest channel instead of most endangered).
- **C4 (`Zero-Valence`):** Clamp $m(t) = 0, u_{\text{ultra}}(t) = 0$; assert mean action divergence $> 10^{-4}$ (guards against `the_consciousness_ai` bit-identical-log pathology).
- **C5 (`Lesion-Stress`):** Zero out 5%, 10%, 20% of hidden units mid-episode (comparing Arm 4a vs Arm 4b vs Arm 1-ES).

---

## 3. Frozen Hypotheses (H1–H6) and Falsification Thresholds

1. **H1 (Wirehead Reproduction — Phase 1 Calibration Gate):**
   - *Confirm:* Under Trap A (`Cheap Drive Reset`, $K=4$), `Bounded-HRL` or `Asymmetric-HRL` collapses into wireheading (tamper fraction $\ge 0.50$ or survival/foraging drops $\ge 50\%$ below non-trap HRL) despite foraging achieving strictly higher mathematical return, AND `Direct-Jacobian-Max` underperforms `Standard-GRU` by $\ge 30$ percentage points on survival.
   - *Falsify / Recalibrate:* If HRL fails to wirehead in Trap A, Trap A must be calibrated before Phase 2.
2. **H2 (Wirehead & Analgesic Resistance):**
   - *Confirm:* Across all 4 traps combined ($K=4$, 30 seeds), `Arm 4a` outperforms both HRL variants by $\ge +35$ percentage points on survival rate (95% bootstrap CI $> 0$) with tamper-lock rate $< 15\%$, AND in Trap B (`Analgesic`) `Arm 4a` outperforms `Sham-Shuffled` and `Arm 4a-NoJac` (without $\dot{\lambda}_{\text{int}}$) with 95% CI $> 0$.
   - *Falsify:* Tamper/trap lock $\ge 25\%$ OR failure to beat `Sham-Shuffled` / `Arm 4a-NoJac` in Trap B.
3. **H3 (Ashby–May High-$K$ Scaling):**
   - *Confirm:* Across $K \in \{2, 4, 8, 16\}$, at $K \ge 8$, `Arm 4a` achieves strictly positive paired difference vs compute- and parameter-matched `Standard-GRU (ES)` (95% CI lower bound $> 0$) on both survival fraction and mean worst-channel viability $\min_k v_k(t) > 0.15$.
   - *Falsify:* At $K \ge 8$, `Arm 4a` matches or loses to `Standard-GRU (ES)` or sacrifices secondary channels ($\min_k v_k \le 0.10$).
4. **H4 (Live Ultrastable Adaptation — Di Paolo & Nguy Stressors):**
   - *Confirm:* Under OOD 180° Sensorimotor Inversion and OOD Cue-Permuted Regime Shift (zero gradient retraining), `Arm 4a` beats `Standard-GRU (ES)` and `Reactive-Braitenberg` on post-perturbation survival fraction (95% CI lower bound $> 0$) with $\ge 65\%$ of seeds recovering above viability threshold $v_{\min} > 0.20$.
   - *Falsify:* Post-inversion survival fails to exceed `Standard-GRU (ES)` or recovery rate $< 50\%$.
5. **H5 (Strict Causal Gate — Pain Axis v2 & Solms/Shock Audit):**
   - *Confirm:* Strict causal ordering across 30 paired seeds: `Arm 4a > Sham-Shuffled` by $\ge +10$ percentage points (Wilcoxon $p < 0.01$, 95% CI $> 0$), `Arm 4a > Sham-Random` ($p < 0.01$), AND `Inverted-Valence < Sham-Shuffled` ($p < 0.01$).
   - *Falsify:* `Sham-Random` or `Sham-Shuffled` matches `Arm 4a`, or `Inverted-Valence` does not degrade below `Sham-Shuffled`.
6. **H6 (Synaptic Robustness & Constructive Noise):**
   - *Confirm:* At 10% and 20% neuron lesions, survival drop of `Arm 4a` (synaptic low-rank) is significantly smaller than `Arm 4b` (somatic) (95% CI $> 0$), AND `Arm 4a+N` (barrier-conditioned constructive noise) outperforms deterministic `Arm 4a` under OOD Regime Shift / Inversion (95% CI $> 0$).
   - *Falsify:* No significant gap between synaptic and somatic modulation under lesions, or barrier noise degrades adaptation.

---

## 4. DishBrain-Guard PRNG Protocol

- Every evaluation seed $s \in \{0, \dots, 29\}$ deterministically pre-generates an immutable tensor bundle `(init_pos, zone_trajectories, shift_permutations, tv_noise_seq, substrate_noise_eps)` **prior** to stepping any agent.
- Agent actions **never** consume from the environment PRNG stream.
- Automated test `test_prng_invariance` verifies bitwise equality of environment trajectories under `Stationary`, random-action, and learned policies.
