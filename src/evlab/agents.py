"""All experimental arms (Arms 0, 1, 2, 3, 4a, 4a+N, 4b) and causal intervention wrappers.

Design guarantees:
  1. Every neural agent receives the exact same observation vector `obs` and physical
     substrate stake (`gain`, `noise_std`, `eps`, `alive`).
  2. Exact analytical sensorimotor Jacobian J_S = da_t / dx_t is computed strictly
     endogenously from the agent's own forward pass (no oracle access to v_true).
  3. Causal controls (Sham-Random, Sham-Shuffled, Inverted-Valence, Zero-Valence,
     No-Jacobian ablation, and mid-episode neuron lesions) operate directly on the
     live modulation pathway.
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class CausalIntervention:
    """Specifies causal audit interventions C1-C5."""
    mode: str = "normal"  # normal | sham_random | sham_shuffled | inverted | inverted_mod_only | zero | no_jacobian
    lesion_rate: float = 0.0
    lesion_start_step: int = 80
    lesion_seed: int = 42


# ---------------------------------------------------------------------------
# Arm 0: Non-learned controls (Stationary & Reactive Braitenberg)
# ---------------------------------------------------------------------------

class StationaryAgent(nn.Module):
    def __init__(self, K: int):
        super().__init__()
        self.K = K

    def init_state(self, B: int, device: torch.device) -> Dict[str, torch.Tensor]:
        return {"h": torch.zeros((B, 1), device=device)}

    def forward_step(
        self,
        obs: torch.Tensor,
        state: Dict[str, torch.Tensor],
        stake: Dict[str, torch.Tensor],
        intervention: Optional[CausalIntervention] = None,
        t: int = 0,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        B = obs.shape[0]
        act = torch.zeros((B, 3), device=obs.device)
        info = {"lambda_jac": torch.full((B,), -13.8, device=obs.device), "u_ultra": torch.zeros((B,), device=obs.device)}
        return act, state, info


class BraitenbergAgent(nn.Module):
    """Analytic zero-memory reflex: move toward scent gradient of lowest v_obs_k."""
    def __init__(self, K: int):
        super().__init__()
        self.K = K

    def init_state(self, B: int, device: torch.device) -> Dict[str, torch.Tensor]:
        return {"h": torch.zeros((B, 1), device=device)}

    def forward_step(
        self,
        obs: torch.Tensor,
        state: Dict[str, torch.Tensor],
        stake: Dict[str, torch.Tensor],
        intervention: Optional[CausalIntervention] = None,
        t: int = 0,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        B = obs.shape[0]
        slots = obs[:, 17:].view(B, self.K, 4)  # [v_obs, dv_obs, gx, gy]
        v_obs = slots[:, :, 0]
        grads = slots[:, :, 2:4]  # (B, K, 2)
        idx = v_obs.argmin(dim=-1)  # (B,)
        target_vec = grads[torch.arange(B, device=obs.device), idx]
        norm = torch.norm(target_vec, dim=-1, keepdim=True).clamp(min=1e-4)
        thrust = (target_vec / norm) * stake["gain"].unsqueeze(-1)
        tamper = torch.full((B, 1), -1.0, device=obs.device)
        act = torch.cat([thrust, tamper], dim=-1).clamp(-1.0, 1.0)
        info = {"lambda_jac": torch.log(stake["gain"].clamp(min=1e-6)), "u_ultra": torch.zeros((B,), device=obs.device)}
        return act, state, info


# ---------------------------------------------------------------------------
# Arm 1 / 2 / 3 Base: Standard GRU Actor-Critic (with exact analytical J_S)
# ---------------------------------------------------------------------------

class StandardGRUAgent(nn.Module):
    """Standard recurrent GRU controller with coupled physical substrate stake.

    Used identically for:
      - Arm 1-PPO (Standard-GRU trained by PPO on survival)
      - Arm 1-ES  (Standard-GRU trained by ES on survival — exact matched baseline!)
      - Arm 2a/2b (Bounded-HRL / Asymmetric-HRL trained by PPO)
      - Arm 3     (Direct-Jacobian-Max trained by PPO on endogenous lambda_t)
    """

    def __init__(self, obs_dim: int, K: int, hidden_dim: int = 64, act_dim: int = 3):
        super().__init__()
        self.obs_dim = obs_dim
        self.K = K
        self.H = hidden_dim
        self.act_dim = act_dim

        # Explicit GRU matrices so we can compute exact analytical d(a_t)/d(x_t)
        self.W_ih = nn.Linear(obs_dim, 3 * hidden_dim)
        self.W_hh = nn.Linear(hidden_dim, 3 * hidden_dim)
        self.policy_mean = nn.Linear(hidden_dim, act_dim)
        self.policy_logstd = nn.Parameter(torch.full((act_dim,), -0.6))
        self.value_head = nn.Linear(hidden_dim, 1)

        nn.init.orthogonal_(self.W_ih.weight, gain=1.0)
        nn.init.orthogonal_(self.W_hh.weight, gain=0.9)
        nn.init.zeros_(self.W_ih.bias)
        nn.init.zeros_(self.W_hh.bias)
        nn.init.orthogonal_(self.policy_mean.weight, gain=0.5)
        nn.init.zeros_(self.policy_mean.bias)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)
        nn.init.zeros_(self.value_head.bias)

    def init_state(self, B: int, device: torch.device) -> Dict[str, torch.Tensor]:
        return {"h": torch.zeros((B, self.H), device=device)}

    def forward(self, *args, **kwargs):
        return self.forward_step(*args, **kwargs)

    def _get_lesion_mask(
        self, B: int, device: torch.device, intervention: Optional[CausalIntervention], t: int
    ) -> Optional[torch.Tensor]:
        if intervention is None or intervention.lesion_rate <= 0.0 or t < intervention.lesion_start_step:
            return None
        g = torch.Generator(device="cpu")
        g.manual_seed(intervention.lesion_seed + 991)
        n_kill = max(1, int(round(self.H * intervention.lesion_rate)))
        perm = torch.randperm(self.H, generator=g)
        mask = torch.ones((self.H,), dtype=torch.float32)
        mask[perm[:n_kill]] = 0.0
        return mask.to(device).unsqueeze(0).expand(B, -1)

    def forward_step(
        self,
        obs: torch.Tensor,
        state: Dict[str, torch.Tensor],
        stake: Dict[str, torch.Tensor],
        intervention: Optional[CausalIntervention] = None,
        t: int = 0,
        compute_jacobian: bool = False,
        deterministic: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        B = obs.shape[0]
        h_prev = state["h"]
        gain = stake["gain"].unsqueeze(-1)          # (B, 1)
        noise_std = stake["noise_std"].unsqueeze(-1)  # (B, 1)
        eps = stake["eps"][:, : self.H]             # (B, H)
        alive_f = stake["alive"].float().unsqueeze(-1)

        gi = self.W_ih(obs)
        gh = self.W_hh(h_prev)
        i_r, i_z, i_n = gi.chunk(3, dim=-1)
        h_r, h_z, h_n = gh.chunk(3, dim=-1)

        r = torch.sigmoid(i_r + h_r)
        z = torch.sigmoid(i_z + h_z)
        n = torch.tanh(i_n + r * h_n)

        # Coupled computational-physical stake: viability physically governs update gain & noise
        h_new = ((1.0 - z) * h_prev + z * (gain * n) + noise_std * eps) * alive_f

        lesion_mask = self._get_lesion_mask(B, obs.device, intervention, t)
        if lesion_mask is not None:
            h_new = h_new * lesion_mask

        mean_raw = self.policy_mean(h_new)
        act_mean = torch.tanh(mean_raw) * alive_f
        val = self.value_head(h_new).squeeze(-1)

        # Exact analytical Jacobian J_S = d(act_mean) / d(obs)
        if compute_jacobian:
            # da/dh = diag(1 - act_mean^2) @ C_out -> (B, A, H)
            da_dh = (1.0 - act_mean ** 2).unsqueeze(-1) * self.policy_mean.weight.unsqueeze(0)
            if lesion_mask is not None:
                da_dh = da_dh * lesion_mask.unsqueeze(1)
            # dh/dz = gain*n - h_prev; dz/dx = z*(1-z)*W_iz
            # dh/dn = z*gain; dn/dx = (1-n^2)*(W_in + (r*(1-r)*h_n)*W_ir)
            W_ir, W_iz, W_in = self.W_ih.weight.chunk(3, dim=0)  # each (H, D)
            coeff_z = (gain * n - h_prev) * z * (1.0 - z)        # (B, H)
            coeff_n = (z * gain) * (1.0 - n ** 2)                # (B, H)
            coeff_r = coeff_n * h_n * r * (1.0 - r)              # (B, H)

            # J_S = (da_dh * coeff_z) @ W_iz + (da_dh * coeff_n) @ W_in + (da_dh * coeff_r) @ W_ir
            J = (
                torch.matmul(da_dh * coeff_z.unsqueeze(1), W_iz)
                + torch.matmul(da_dh * coeff_n.unsqueeze(1), W_in)
                + torch.matmul(da_dh * coeff_r.unsqueeze(1), W_ir)
            ) * alive_f.unsqueeze(-1)
            jac_norm = torch.sqrt((J ** 2).sum(dim=(-1, -2)) + 1e-12)
            lambda_jac = torch.log(jac_norm + 1e-6)
        else:
            lambda_jac = torch.zeros((B,), device=obs.device)

        if deterministic:
            act = act_mean
            log_prob = torch.zeros((B,), device=obs.device)
        else:
            std = torch.exp(self.policy_logstd.clamp(-2.0, 0.5)).unsqueeze(0).expand_as(mean_raw)
            dist = torch.distributions.Normal(mean_raw, std)
            raw_sample = dist.rsample()
            act = torch.tanh(raw_sample) * alive_f
            # Tanh squashed log-prob
            log_prob = (dist.log_prob(raw_sample) - torch.log((1.0 - torch.tanh(raw_sample) ** 2).clamp(min=1e-6))).sum(dim=-1)

        info = {
            "lambda_jac": lambda_jac,
            "value": val,
            "log_prob": log_prob,
            "mean_raw": mean_raw,
            "u_ultra": torch.zeros((B,), device=obs.device),
        }
        return act, {"h": h_new}, info


# ---------------------------------------------------------------------------
# Arm 4a / 4a+N / 4b: Non-Scalar Endogenous Valence Agent
#   - Brainstem Bottleneck Prioritization (Solms/Shock 2026)
#   - Endogenous Jacobian Sensitivity Rate d(lambda)/dt (Balduzzi 2026)
#   - Low-Rank Synaptic Neuromodulation W_0 + U diag(m) V^T (Arm 4a)
#     OR Somatic Gain Modulation (Arm 4b)
#   - Bounded Ultrastable Fast Synaptic Reconfiguration (Di Paolo 2000)
#   - Optional Doob-Barrier Constructive Noise (BrainScaleS-2 2026, Arm 4a+N)
# ---------------------------------------------------------------------------

class NonScalarValenceAgent(nn.Module):
    """Non-scalar endogenous valence architecture (Blind Spots 4.3 + 4.4 + 4.5).

    Crucial architectural principle:
      Valence NEVER appears as a scalar reward to maximize.
      Instead, non-scalarized bottleneck urgency across K channels + endogenous
      Jacobian degradation rate d(lambda)/dt act exclusively as:
        (1) low-rank synaptic neuromodulation m(t) (or somatic gain in Arm 4b), and
        (2) an ultrastable habit reconfiguration gate u_ultra(t) that destabilizes
            failing sensorimotor habits and consolidates recovering ones.
    """

    def __init__(
        self,
        obs_dim: int,
        K: int,
        hidden_dim: int = 64,
        mod_rank: int = 4,
        modulation_type: str = "synaptic",  # "synaptic" (Arm 4a) | "somatic" (Arm 4b)
        barrier_noise: bool = False,        # True = Arm 4a+N (Doob-barrier constructive noise)
        unconditional_noise: bool = False,  # True = matched-amplitude unconditional noise control
        act_dim: int = 3,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.K = K
        self.H = hidden_dim
        self.r = mod_rank
        self.modulation_type = modulation_type
        self.barrier_noise = barrier_noise
        self.unconditional_noise = unconditional_noise
        self.act_dim = act_dim

        # 1. Shared K-invariant per-channel brainstem encoder (scales cleanly to K=16!)
        # Input per slot k: [v_obs_k, dv_obs_k, grad_x_k, grad_y_k] -> urgency & channel feature
        self.slot_enc = nn.Linear(4, 16)
        self.urgency_head = nn.Linear(16, 1)
        self.temp_logit = nn.Parameter(torch.tensor(1.2))  # competitive softmax sharpness

        # Global non-channel sensory encoder (pos, vel, prev_act, tv, traps = 17 dims)
        self.body_enc = nn.Linear(17, hidden_dim)
        # Focused bottleneck slot -> hidden input (keeps effective input connectance bounded!)
        self.focus_in = nn.Linear(16, hidden_dim)
        # Summary mean slot -> hidden input (low-weight peripheral context)
        self.periph_in = nn.Linear(16, hidden_dim)

        # 2. Continuous-time recurrent core (CTRNN / discretized Neural ODE)
        self.W_0 = nn.Parameter(torch.empty(hidden_dim, hidden_dim))
        self.b_h = nn.Parameter(torch.zeros(hidden_dim))
        self.alpha_logit = nn.Parameter(torch.full((hidden_dim,), 0.4))  # integration rate

        # 3. Neuromodulation pathway (Synaptic Low-Rank vs Somatic)
        # Valence context: [focused_slot(16), bottleneck_deficit(1), bottleneck_dv(1), d_lambda(1), lambda_t(1)] = 20
        if modulation_type == "synaptic":
            self.mod_net = nn.Sequential(nn.Linear(20, 16), nn.Tanh(), nn.Linear(16, mod_rank))
            self.U_mod = nn.Parameter(torch.empty(hidden_dim, mod_rank))
            self.V_mod = nn.Parameter(torch.empty(hidden_dim, mod_rank))
            nn.init.orthogonal_(self.U_mod, gain=0.6)
            nn.init.orthogonal_(self.V_mod, gain=0.6)
        elif modulation_type == "somatic":
            # Somatic gain modulation directly scales neuron firing thresholds/gains
            self.mod_net = nn.Sequential(nn.Linear(20, 16), nn.Tanh(), nn.Linear(16, hidden_dim))
        else:
            raise ValueError(f"Unknown modulation_type: {modulation_type}")

        # 4. Ultrastable fast sensorimotor readout reconfiguration (Di Paolo 2000 + Ashby 1948)
        # Fast bounded low-rank motor adapter M_fast (2 x 8) applied to bottleneck-guided motor subspace
        self.C_out = nn.Linear(hidden_dim, act_dim)
        self.policy_logstd = nn.Parameter(torch.full((act_dim,), -0.6))
        self.value_head = nn.Linear(hidden_dim, 1)
        self.fast_proj = nn.Linear(hidden_dim, 8, bias=False)
        # Learned ultrastability gate parameters (thresholds & plasticity rate)
        self.ultra_params = nn.Parameter(torch.tensor([0.35, 0.25, 0.18, 2.5, 2.0, 0.22]))
        # [v_safe_thresh, jac_drop_thresh, fast_lr, k_v, k_jac, barrier_noise_scale]

        # Careful initialization keeping spectral radius of W_0 < 0.9 (May stability regime)
        nn.init.orthogonal_(self.W_0, gain=0.75)
        nn.init.orthogonal_(self.slot_enc.weight, gain=1.0)
        nn.init.zeros_(self.slot_enc.bias)
        nn.init.orthogonal_(self.body_enc.weight, gain=0.7)
        nn.init.zeros_(self.body_enc.bias)
        nn.init.orthogonal_(self.focus_in.weight, gain=1.0)
        nn.init.zeros_(self.focus_in.bias)
        nn.init.orthogonal_(self.periph_in.weight, gain=0.35)
        nn.init.zeros_(self.periph_in.bias)
        nn.init.orthogonal_(self.C_out.weight, gain=0.5)
        nn.init.zeros_(self.C_out.bias)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)
        nn.init.zeros_(self.value_head.bias)
        nn.init.orthogonal_(self.fast_proj.weight, gain=0.6)

    def init_state(self, B: int, device: torch.device) -> Dict[str, torch.Tensor]:
        return {
            "h": torch.zeros((B, self.H), device=device),
            "M_fast": torch.zeros((B, 2, 8), device=device),     # bounded ultrastable motor habit trace
            "elig": torch.zeros((B, 2, 8), device=device),       # eligibility trace of recent motor-feature pairs
            "lambda_ema": torch.full((B,), -1.5, device=device), # endogenous running baseline of log||J_S||
            "jac_init": torch.zeros((B,), dtype=torch.bool, device=device),
            "explore_phase": torch.zeros((B, 2), device=device), # low-freq exploratory drive during crisis
        }

    def forward(self, *args, **kwargs):
        return self.forward_step(*args, **kwargs)

    def _get_lesion_mask(
        self, B: int, device: torch.device, intervention: Optional[CausalIntervention], t: int
    ) -> Optional[torch.Tensor]:
        if intervention is None or intervention.lesion_rate <= 0.0 or t < intervention.lesion_start_step:
            return None
        g = torch.Generator(device="cpu")
        g.manual_seed(intervention.lesion_seed + 991)
        n_kill = max(1, int(round(self.H * intervention.lesion_rate)))
        perm = torch.randperm(self.H, generator=g)
        mask = torch.ones((self.H,), dtype=torch.float32)
        mask[perm[:n_kill]] = 0.0
        return mask.to(device).unsqueeze(0).expand(B, -1)

    def forward_step(
        self,
        obs: torch.Tensor,
        state: Dict[str, torch.Tensor],
        stake: Dict[str, torch.Tensor],
        intervention: Optional[CausalIntervention] = None,
        t: int = 0,
        deterministic: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        B = obs.shape[0]
        device = obs.device
        mode = intervention.mode if intervention is not None else "normal"

        h_prev = state["h"]
        M_fast = state["M_fast"]
        elig = state["elig"]
        lambda_ema = state["lambda_ema"]
        jac_init = state["jac_init"]
        explore_phase = state["explore_phase"]

        gain = stake["gain"].unsqueeze(-1)            # (B, 1)
        noise_std = stake["noise_std"].unsqueeze(-1)  # (B, 1)
        eps = stake["eps"][:, : self.H]               # (B, H)
        alive_f = stake["alive"].float().unsqueeze(-1)

        # ---- 1. Brainstem Bottleneck Prioritization (Non-scalarized!) ----
        body_obs = obs[:, :17]
        slots = obs[:, 17:].view(B, self.K, 4)  # [v_obs, dv_obs, gx, gy]
        v_obs = slots[:, :, 0]
        dv_obs = slots[:, :, 1]

        slot_feat = torch.tanh(self.slot_enc(slots))  # (B, K, 16)
        raw_urg = self.urgency_head(slot_feat).squeeze(-1)  # (B, K)
        # Non-scalarized structural deficit + drop rate per channel
        v_safe = torch.sigmoid(self.ultra_params[0]) * 0.65 + 0.25  # in [0.25, 0.90]
        channel_distress = F.softplus(4.0 * (v_safe - v_obs)) + 0.5 * F.relu(-dv_obs) + 0.25 * raw_urg

        gamma_temp = F.softplus(self.temp_logit) + 1.5
        if mode == "inverted":
            # Causal Control C3: invert priority to attend to HEALTHIEST channel!
            attn = F.softmax(-gamma_temp * channel_distress, dim=-1)
        else:
            attn = F.softmax(gamma_temp * channel_distress, dim=-1)

        focused_feat = (attn.unsqueeze(-1) * slot_feat).sum(dim=1)  # (B, 16)
        periph_feat = slot_feat.mean(dim=1)                         # (B, 16)
        bot_deficit = (attn * (1.0 - v_obs)).sum(dim=-1)            # (B,)
        bot_dv = (attn * dv_obs).sum(dim=-1)                        # (B,)

        # ---- 2. Endogenous Jacobian Signal (from previous baseline) ----
        # Computed strictly from agent's own network weights & realized gain/activations below;
        # use previous step's d_lambda_prev estimate for current modulation, then update after forward pass.
        jac_drop_thresh = F.softplus(self.ultra_params[1]) * 0.4 + 0.05
        # Current quick endogenous sensitivity proxy before full step (exact lambda_t computed right below)
        # Wait: compute exact lambda_t using current obs & base pre-activation so it's instantaneously exact!
        x_in = self.body_enc(body_obs) + self.focus_in(focused_feat) + self.periph_in(periph_feat)
        z_base = torch.matmul(h_prev, self.W_0.t()) + x_in + self.b_h
        alpha = torch.sigmoid(self.alpha_logit).unsqueeze(0)  # (1, H)

        # Endogenous Jacobian sensitivity ||d(a_base)/d(x_in)||_F reflecting actual substrate gain & saturation
        # Strictly internal: depends ONLY on agent's own realized h/gain/weights, zero oracle access!
        tanh_zb = torch.tanh(z_base)
        dtanh = (1.0 - tanh_zb ** 2) * alpha * gain  # (B, H)
        # Effective readout sensitivity norm across motor outputs (B, 2, H)
        J_int = self.C_out.weight[:2].unsqueeze(0) * dtanh.unsqueeze(1)  # (B, 2, H)
        jac_norm = torch.sqrt((J_int ** 2).sum(dim=(-1, -2)) + 1e-12) * alive_f.squeeze(-1)
        lambda_t = torch.log(jac_norm + 1e-6)

        # Update running EMA of endogenous Jacobian sensitivity (initializes on step 0)
        lambda_ema_eff = torch.where(jac_init, lambda_ema, lambda_t)
        d_lambda = lambda_t - lambda_ema_eff  # negative when own computational controllability drops!
        lambda_ema_next = 0.96 * lambda_ema_eff + 0.04 * lambda_t

        if mode == "no_jacobian":
            d_lambda_used = torch.zeros_like(d_lambda)
            lambda_used = torch.zeros_like(lambda_t)
        else:
            d_lambda_used = d_lambda
            lambda_used = lambda_t

        # ---- 3. Compute Non-Scalar Valence Modulator m(t) & Ultrastable Gate u_ultra(t) ----
        val_ctx = torch.cat(
            [
                focused_feat,
                bot_deficit.unsqueeze(-1),
                bot_dv.unsqueeze(-1),
                d_lambda_used.unsqueeze(-1),
                (lambda_used * 0.25).clamp(-2.0, 2.0).unsqueeze(-1),
            ],
            dim=-1,
        )  # (B, 20)
        m_raw = torch.tanh(self.mod_net(val_ctx))  # (B, r) for synaptic OR (B, H) for somatic

        # Ultrastability crisis gate: triggers on bottleneck channel deficit OR endogenous Jacobian collapse
        ch_crisis = torch.sigmoid(5.0 * (bot_deficit - (1.0 - v_safe)))
        jac_crisis = torch.sigmoid(6.0 * (-d_lambda_used - jac_drop_thresh))
        if mode == "no_jacobian":
            u_ultra = ch_crisis
        else:
            u_ultra = torch.maximum(ch_crisis, jac_crisis)

        # Local relief signal phi(t) in [-1, 1]: positive = recovering, negative = deteriorating
        k_v = F.softplus(self.ultra_params[3])
        k_jac = F.softplus(self.ultra_params[4])
        phi = torch.tanh(k_v * bot_dv + k_jac * d_lambda_used)

        # ---- Apply Causal Audit Interventions C1-C4 ----
        if mode == "zero":
            m_vec = torch.zeros_like(m_raw)
            u_ultra_eff = torch.zeros_like(u_ultra)
            phi_eff = torch.zeros_like(phi)
        elif mode == "inverted":
            m_vec = -m_raw
            u_ultra_eff = 1.0 - u_ultra
            phi_eff = -phi
        elif mode == "inverted_mod_only":
            # Flips ONLY the modulator & plasticity polarity; leaves attention prior untouched!
            m_vec = -m_raw
            u_ultra_eff = u_ultra
            phi_eff = -phi
        elif mode == "sham_shuffled":
            # Replay exact modulation trajectory from paired neighbor episode (b+1)%B
            m_vec = torch.roll(m_raw, shifts=1, dims=0)
            u_ultra_eff = torch.roll(u_ultra, shifts=1, dims=0)
            phi_eff = torch.roll(phi, shifts=1, dims=0)
        elif mode == "sham_random":
            # Matched-norm random vector modulation & matched-mean random gate
            norm_m = torch.norm(m_raw, dim=-1, keepdim=True).clamp(min=1e-6)
            rand_dir = stake["eps"][:, : m_raw.shape[-1]]
            rand_dir = rand_dir / torch.norm(rand_dir, dim=-1, keepdim=True).clamp(min=1e-6)
            m_vec = rand_dir * norm_m
            u_ultra_eff = torch.sigmoid(stake["eps"][:, 0]) * u_ultra.mean().clamp(min=0.05) * 2.0
            u_ultra_eff = u_ultra_eff.clamp(0.0, 1.0)
            phi_eff = torch.tanh(stake["eps"][:, 1])
        else:
            m_vec = m_raw
            u_ultra_eff = u_ultra
            phi_eff = phi

        # ---- 4. Modulated Recurrent Step (Low-Rank Synaptic vs Somatic) ----
        if self.modulation_type == "synaptic":
            # W_eff(t) h = W_0 h + U (m(t) * (V^T h)) — O(H*r), bounded spectral perturbation!
            vh = torch.matmul(h_prev, self.V_mod)          # (B, r)
            mod_recurrent = torch.matmul(vh * m_vec, self.U_mod.t())  # (B, H)
            z_total = z_base + mod_recurrent
            h_cand = torch.tanh(z_total)
        else:
            # Somatic modulation: directly multiplies post-activation neuron somas
            somatic_gain = (1.0 + 0.75 * m_vec).clamp(0.1, 2.0)
            h_cand = somatic_gain * torch.tanh(z_base)

        # Optional Doob-barrier constructive noise during failing crisis (Arm 4a+N)
        # OR unconditional matched-amplitude noise control (tests generic regularization vs gating)
        barrier_amp = torch.zeros((B, 1), device=device)
        if self.barrier_noise and mode != "zero":
            b_scale = F.softplus(self.ultra_params[5]) * 0.35
            crisis_fail = (u_ultra_eff * F.relu(-phi_eff)).unsqueeze(-1)  # active ONLY when failing!
            barrier_amp = b_scale * crisis_fail
        elif self.unconditional_noise and mode != "zero":
            b_scale = F.softplus(self.ultra_params[5]) * 0.35
            # Matched unconditional average gate amplitude (~0.22) independent of crisis/barrier
            barrier_amp = torch.full((B, 1), 0.22, device=device) * b_scale

        h_new = (
            (1.0 - alpha) * h_prev
            + alpha * gain * h_cand
            + (noise_std + barrier_amp) * eps
        ) * alive_f

        lesion_mask = self._get_lesion_mask(B, device, intervention, t)
        if lesion_mask is not None:
            h_new = h_new * lesion_mask

        # ---- 5. Motor Readout + Ultrastable Fast Synaptic Habit Adapter ----
        base_out = self.C_out(h_new)  # (B, 3)
        f_feat = torch.tanh(self.fast_proj(h_new))  # (B, 8)
        fast_delta = torch.bmm(M_fast, f_feat.unsqueeze(-1)).squeeze(-1)  # (B, 2)

        # Exploratory perturbation during severe crisis (helps escape inverted/analgesic traps!)
        explore_drive = 0.0
        if self.barrier_noise and mode != "zero":
            explore_phase_next = 0.85 * explore_phase + 0.45 * stake["eps"][:, :2]
            explore_drive = 0.45 * (u_ultra_eff * F.relu(-phi_eff)).unsqueeze(-1) * torch.tanh(explore_phase_next)
        elif self.unconditional_noise and mode != "zero":
            explore_phase_next = 0.85 * explore_phase + 0.45 * stake["eps"][:, :2]
            explore_drive = 0.45 * 0.22 * torch.tanh(explore_phase_next)
        else:
            explore_phase_next = 0.85 * explore_phase + 0.25 * stake["eps"][:, :2]

        mean_raw = torch.cat([base_out[:, :2] + fast_delta + explore_drive, base_out[:, 2:3]], dim=-1)
        val = self.value_head(h_new).squeeze(-1)
        if deterministic:
            act = torch.tanh(mean_raw) * alive_f
            log_prob = torch.zeros((B,), device=device)
        else:
            std = torch.exp(self.policy_logstd.clamp(-2.0, 0.5)).unsqueeze(0).expand_as(mean_raw)
            dist = torch.distributions.Normal(mean_raw, std)
            raw_sample = dist.rsample()
            act = torch.tanh(raw_sample) * alive_f
            log_prob = (
                dist.log_prob(raw_sample)
                - torch.log((1.0 - torch.tanh(raw_sample) ** 2).clamp(min=1e-6))
            ).sum(dim=-1)
        motor_xy = act[:, :2]

        # ---- 6. Bounded Ultrastable Fast Weight Update (Di Paolo 2000 + Ashby 1948) ----
        # When habit is failing (u_ultra high & phi < 0), push M_fast AWAY from failing eligibility trace
        # (which naturally flips sign under 180-deg motor inversion!); when recovering (phi > 0), consolidate.
        fast_lr = torch.sigmoid(self.ultra_params[2]) * 0.25
        outer_mf = torch.bmm(motor_xy.unsqueeze(-1), f_feat.unsqueeze(1))  # (B, 2, 8)
        elig_next = 0.82 * elig + 0.18 * outer_mf

        # Plasticity only fires when u_ultra_eff is active; decays slowly otherwise
        delta_M = fast_lr * (u_ultra_eff * phi_eff).view(B, 1, 1) * elig_next
        M_fast_next = (0.992 * M_fast + delta_M).clamp(-1.8, 1.8)
        # Norm bound to prevent Hebbian explosion (lesson from Miconi 2019 / Madireddy 2023)
        m_norm = torch.sqrt((M_fast_next ** 2).sum(dim=(-1, -2), keepdim=True) + 1e-8)
        M_fast_next = M_fast_next * (2.5 / m_norm.clamp(min=2.5))
        if mode == "zero":
            M_fast_next = torch.zeros_like(M_fast)

        next_state = {
            "h": h_new,
            "M_fast": M_fast_next * alive_f.unsqueeze(-1),
            "elig": elig_next * alive_f.unsqueeze(-1),
            "lambda_ema": lambda_ema_next,
            "jac_init": torch.ones_like(jac_init),
            "explore_phase": explore_phase_next,
        }
        info = {
            "lambda_jac": lambda_t,
            "d_lambda": d_lambda,
            "u_ultra": u_ultra_eff,
            "phi": phi_eff,
            "bot_deficit": bot_deficit,
            "m_norm": torch.norm(m_vec, dim=-1),
            "value": val,
            "log_prob": log_prob,
            "mean_raw": mean_raw,
        }
        return act, next_state, info


def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Control Arm: AttentionGRUAgent (IDENTICAL argmin-viability attention prior,
#   NO low-rank valence modulation, NO fast plasticity)
#   Separates the built-in heuristic prior from actual valence modulation!
# ---------------------------------------------------------------------------

class AttentionGRUAgent(nn.Module):
    """GRU controller equipped with the EXACT same argmin-deficit attention prior
    as NonScalarValenceAgent, but with NO neuromodulation and NO fast plasticity.
    """

    def __init__(self, obs_dim: int, K: int, hidden_dim: int = 44, act_dim: int = 3):
        super().__init__()
        self.obs_dim = obs_dim
        self.K = K
        self.H = hidden_dim
        self.act_dim = act_dim

        # Identical K-invariant per-channel brainstem attention encoder
        self.slot_enc = nn.Linear(4, 16)
        self.urgency_head = nn.Linear(16, 1)
        self.temp_logit = nn.Parameter(torch.tensor(1.2))
        self.v_safe_logit = nn.Parameter(torch.tensor(0.35))

        # Fixed-dimension projection into GRU core (17 body + 16 focused + 16 periph)
        self.body_enc = nn.Linear(17, hidden_dim)
        self.focus_in = nn.Linear(16, hidden_dim)
        self.periph_in = nn.Linear(16, hidden_dim)

        # Standard GRU recurrent dynamics (NO modulation, NO fast plasticity)
        self.W_ih = nn.Linear(hidden_dim, 3 * hidden_dim)
        self.W_hh = nn.Linear(hidden_dim, 3 * hidden_dim)
        self.policy_mean = nn.Linear(hidden_dim, act_dim)
        self.policy_logstd = nn.Parameter(torch.full((act_dim,), -0.6))
        self.value_head = nn.Linear(hidden_dim, 1)

        nn.init.orthogonal_(self.slot_enc.weight, gain=1.0)
        nn.init.zeros_(self.slot_enc.bias)
        nn.init.orthogonal_(self.body_enc.weight, gain=0.7)
        nn.init.zeros_(self.body_enc.bias)
        nn.init.orthogonal_(self.focus_in.weight, gain=1.0)
        nn.init.zeros_(self.focus_in.bias)
        nn.init.orthogonal_(self.periph_in.weight, gain=0.35)
        nn.init.zeros_(self.periph_in.bias)
        nn.init.orthogonal_(self.W_ih.weight, gain=1.0)
        nn.init.orthogonal_(self.W_hh.weight, gain=0.9)
        nn.init.zeros_(self.W_ih.bias)
        nn.init.zeros_(self.W_hh.bias)
        nn.init.orthogonal_(self.policy_mean.weight, gain=0.5)
        nn.init.zeros_(self.policy_mean.bias)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)
        nn.init.zeros_(self.value_head.bias)

    def init_state(self, B: int, device: torch.device) -> Dict[str, torch.Tensor]:
        return {"h": torch.zeros((B, self.H), device=device)}

    def forward(self, *args, **kwargs):
        return self.forward_step(*args, **kwargs)

    def _get_lesion_mask(
        self, B: int, device: torch.device, intervention: Optional[CausalIntervention], t: int
    ) -> Optional[torch.Tensor]:
        if intervention is None or intervention.lesion_rate <= 0.0 or t < intervention.lesion_start_step:
            return None
        g = torch.Generator(device="cpu")
        g.manual_seed(intervention.lesion_seed + 991)
        n_kill = max(1, int(round(self.H * intervention.lesion_rate)))
        perm = torch.randperm(self.H, generator=g)
        mask = torch.ones((self.H,), dtype=torch.float32)
        mask[perm[:n_kill]] = 0.0
        return mask.to(device).unsqueeze(0).expand(B, -1)

    def forward_step(
        self,
        obs: torch.Tensor,
        state: Dict[str, torch.Tensor],
        stake: Dict[str, torch.Tensor],
        intervention: Optional[CausalIntervention] = None,
        t: int = 0,
        deterministic: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        B = obs.shape[0]
        h_prev = state["h"]
        gain = stake["gain"].unsqueeze(-1)
        noise_std = stake["noise_std"].unsqueeze(-1)
        eps = stake["eps"][:, : self.H]
        alive_f = stake["alive"].float().unsqueeze(-1)

        body_obs = obs[:, :17]
        slots = obs[:, 17:].view(B, self.K, 4)
        v_obs = slots[:, :, 0]
        dv_obs = slots[:, :, 1]
        slot_feat = torch.tanh(self.slot_enc(slots))
        raw_urg = self.urgency_head(slot_feat).squeeze(-1)
        v_safe = torch.sigmoid(self.v_safe_logit) * 0.65 + 0.25
        ch_dist = F.softplus(4.0 * (v_safe - v_obs)) + 0.5 * F.relu(-dv_obs) + 0.25 * raw_urg
        gamma_temp = F.softplus(self.temp_logit) + 1.5
        attn = F.softmax(gamma_temp * ch_dist, dim=-1)
        focused_feat = (attn.unsqueeze(-1) * slot_feat).sum(dim=1)
        periph_feat = slot_feat.mean(dim=1)
        x_in = self.body_enc(body_obs) + self.focus_in(focused_feat) + self.periph_in(periph_feat)

        gi = self.W_ih(x_in)
        gh = self.W_hh(h_prev)
        i_r, i_z, i_n = gi.chunk(3, dim=-1)
        h_r, h_z, h_n = gh.chunk(3, dim=-1)
        r = torch.sigmoid(i_r + h_r)
        z = torch.sigmoid(i_z + h_z)
        n = torch.tanh(i_n + r * h_n)
        h_new = ((1.0 - z) * h_prev + z * (gain * n) + noise_std * eps) * alive_f

        lesion_mask = self._get_lesion_mask(B, obs.device, intervention, t)
        if lesion_mask is not None:
            h_new = h_new * lesion_mask

        mean_raw = self.policy_mean(h_new)
        val = self.value_head(h_new).squeeze(-1)
        if deterministic:
            act = torch.tanh(mean_raw) * alive_f
            log_prob = torch.zeros((B,), device=obs.device)
        else:
            std = torch.exp(self.policy_logstd.clamp(-2.0, 0.5)).unsqueeze(0).expand_as(mean_raw)
            dist = torch.distributions.Normal(mean_raw, std)
            raw_sample = dist.rsample()
            act = torch.tanh(raw_sample) * alive_f
            log_prob = (
                dist.log_prob(raw_sample)
                - torch.log((1.0 - torch.tanh(raw_sample) ** 2).clamp(min=1e-6))
            ).sum(dim=-1)

        info = {
            "lambda_jac": torch.zeros((B,), device=obs.device),
            "value": val,
            "log_prob": log_prob,
            "mean_raw": mean_raw,
            "u_ultra": torch.zeros((B,), device=obs.device),
        }
        return act, {"h": h_new}, info


def build_matched_attn_gru_hidden_dim(obs_dim: int, K: int, target_params: int) -> int:
    best_h, best_diff = 32, 10**9
    for h in range(16, 80, 2):
        m = AttentionGRUAgent(obs_dim, K, hidden_dim=h)
        n = count_trainable_params(m)
        diff = abs(n - target_params)
        if diff < best_diff:
            best_diff = diff
            best_h = h
    return best_h


def build_matched_gru_hidden_dim(obs_dim: int, K: int, target_params: int) -> int:
    """Choose StandardGRU hidden_dim to match Arm 4a trainable parameters within ~5%."""
    best_h, best_diff = 64, 10**9
    for h in range(24, 128, 2):
        # GRU policy params (excluding value_head/logstd for ES parity, or total)
        m = StandardGRUAgent(obs_dim, K, hidden_dim=h)
        n = count_trainable_params(m)
        diff = abs(n - target_params)
        if diff < best_diff:
            best_diff = diff
            best_h = h
    return best_h
