"""GPU-batched trainers: PPO (for Arms 1-PPO, 2a, 2b, 3) and vmap Antithetic ES
(for matched Arm 1-ES, Arm 4a, Arm 4a+N, Arm 4b).

Both trainers enforce matched environment-step budgets and deterministic seeding.
"""

from typing import Callable, Dict, List, Optional, Tuple
import copy
import math
import torch
import torch.nn as nn
from torch.func import functional_call, vmap

from .config import EnvConfig, TrainConfig
from .env import PrecariousArena, make_episode_bundle
from .agents import StandardGRUAgent, AttentionGRUAgent, NonScalarValenceAgent, CausalIntervention


# ---------------------------------------------------------------------------
# 1. GPU-Batched PPO Trainer (Arms 1-PPO, 2a-HRL-Sym, 2b-HRL-Asym, 3-DirectJac)
# ---------------------------------------------------------------------------

@torch.jit.script
def _fast_gru_scan(
    i_r_all: torch.Tensor,
    i_z_all: torch.Tensor,
    i_n_all: torch.Tensor,
    w_hh: torch.Tensor,
    b_hh: torch.Tensor,
    alive_buf: torch.Tensor,
    gain_buf: torch.Tensor,
    nstd_buf: torch.Tensor,
    eps_buf: torch.Tensor,
    tbptt: int = 50,
) -> torch.Tensor:
    T = i_r_all.shape[0]
    B = i_r_all.shape[1]
    H = i_r_all.shape[2]
    h = torch.zeros((B, H), device=i_r_all.device, dtype=i_r_all.dtype)
    out = torch.empty((T, B, H), device=i_r_all.device, dtype=i_r_all.dtype)
    for t in range(T):
        if t > 0 and (t % tbptt == 0):
            h = h.detach()
        gh = torch.nn.functional.linear(h, w_hh, b_hh)
        h_r, h_z, h_n = gh.chunk(3, dim=-1)
        r = torch.sigmoid(i_r_all[t] + h_r)
        z = torch.sigmoid(i_z_all[t] + h_z)
        n = torch.tanh(i_n_all[t] + r * h_n)
        al = alive_buf[t].unsqueeze(-1)
        g = gain_buf[t].unsqueeze(-1)
        ns = nstd_buf[t].unsqueeze(-1)
        h = ((1.0 - z) * h + z * (g * n) + ns * eps_buf[t]) * al
        out[t] = h
    return out


@torch.jit.script
def _fast_valence_scan(
    x_in_all: torch.Tensor,
    focused_feat_all: torch.Tensor,
    bot_deficit_all: torch.Tensor,
    bot_dv_all: torch.Tensor,
    alive_buf: torch.Tensor,
    gain_buf: torch.Tensor,
    nstd_buf: torch.Tensor,
    eps_buf: torch.Tensor,
    W_0: torch.Tensor,
    b_h: torch.Tensor,
    alpha: torch.Tensor,
    C_out_w: torch.Tensor,
    C_out_b: torch.Tensor,
    val_w: torch.Tensor,
    val_b: torch.Tensor,
    fast_proj_w: torch.Tensor,
    mod_w0: torch.Tensor,
    mod_b0: torch.Tensor,
    mod_w1: torch.Tensor,
    mod_b1: torch.Tensor,
    U_mod: torch.Tensor,
    V_mod: torch.Tensor,
    ultra_params: torch.Tensor,
    is_synaptic: bool,
    barrier_noise: bool,
    unconditional_noise: bool,
    tbptt: int = 50,
) -> Tuple[torch.Tensor, torch.Tensor]:
    T = x_in_all.shape[0]
    B = x_in_all.shape[1]
    H = W_0.shape[0]
    dev = x_in_all.device
    dt = x_in_all.dtype

    h = torch.zeros((B, H), device=dev, dtype=dt)
    M_fast = torch.zeros((B, 2, 8), device=dev, dtype=dt)
    elig = torch.zeros((B, 2, 8), device=dev, dtype=dt)
    lambda_ema = torch.full((B,), -1.5, device=dev, dtype=dt)
    explore_phase = torch.zeros((B, 2), device=dev, dtype=dt)

    means_out = torch.empty((T, B, 3), device=dev, dtype=dt)
    vals_out = torch.empty((T, B), device=dev, dtype=dt)

    v_safe = torch.sigmoid(ultra_params[0]) * 0.65 + 0.25
    jac_drop_thresh = torch.nn.functional.softplus(ultra_params[1]) * 0.4 + 0.05
    fast_lr = torch.sigmoid(ultra_params[2]) * 0.25
    k_v = torch.nn.functional.softplus(ultra_params[3])
    k_jac = torch.nn.functional.softplus(ultra_params[4])
    b_scale = torch.nn.functional.softplus(ultra_params[5]) * 0.35

    W_0_t = W_0.t()
    U_mod_t = U_mod.t()
    C_xy = C_out_w[:2].unsqueeze(0)

    for t in range(T):
        if t > 0 and (t % tbptt == 0):
            h = h.detach()
            M_fast = M_fast.detach()
            elig = elig.detach()
            lambda_ema = lambda_ema.detach()
            explore_phase = explore_phase.detach()

        al_f = alive_buf[t].unsqueeze(-1)
        g = gain_buf[t].unsqueeze(-1)
        ns = nstd_buf[t].unsqueeze(-1)
        ep = eps_buf[t]

        z_base = torch.matmul(h, W_0_t) + x_in_all[t] + b_h
        tanh_zb = torch.tanh(z_base)
        dtanh = (1.0 - tanh_zb * tanh_zb) * alpha * g
        J_int = C_xy * dtanh.unsqueeze(1)
        jac_norm = torch.sqrt((J_int * J_int).sum(dim=2).sum(dim=1) + 1e-12) * alive_buf[t]
        lambda_t = torch.log(jac_norm + 1e-6)

        if t == 0:
            lambda_ema_eff = lambda_t
        else:
            lambda_ema_eff = lambda_ema
        d_lambda = lambda_t - lambda_ema_eff
        lambda_ema = 0.96 * lambda_ema_eff + 0.04 * lambda_t

        bd = bot_deficit_all[t]
        bdv = bot_dv_all[t]
        val_ctx = torch.cat(
            [
                focused_feat_all[t],
                bd.unsqueeze(-1),
                bdv.unsqueeze(-1),
                d_lambda.unsqueeze(-1),
                (lambda_t * 0.25).clamp(-2.0, 2.0).unsqueeze(-1),
            ],
            dim=-1,
        )
        m_hid = torch.tanh(torch.nn.functional.linear(val_ctx, mod_w0, mod_b0))
        m_vec = torch.tanh(torch.nn.functional.linear(m_hid, mod_w1, mod_b1))

        ch_crisis = torch.sigmoid(5.0 * (bd - (1.0 - v_safe)))
        jac_crisis = torch.sigmoid(6.0 * (-d_lambda - jac_drop_thresh))
        u_ultra = torch.maximum(ch_crisis, jac_crisis)
        phi = torch.tanh(k_v * bdv + k_jac * d_lambda)

        if is_synaptic:
            vh = torch.matmul(h, V_mod)
            mod_rec = torch.matmul(vh * m_vec, U_mod_t)
            h_cand = torch.tanh(z_base + mod_rec)
        else:
            somatic_gain = (1.0 + 0.75 * m_vec).clamp(0.1, 2.0)
            h_cand = somatic_gain * tanh_zb

        if barrier_noise:
            crisis_fail = (u_ultra * torch.relu(-phi)).unsqueeze(-1)
            barrier_amp = b_scale * crisis_fail
        elif unconditional_noise:
            barrier_amp = torch.full((B, 1), 0.22, device=dev, dtype=dt) * b_scale
        else:
            barrier_amp = torch.zeros((B, 1), device=dev, dtype=dt)

        h = ((1.0 - alpha) * h + alpha * g * h_cand + (ns + barrier_amp) * ep) * al_f

        base_out = torch.nn.functional.linear(h, C_out_w, C_out_b)
        f_feat = torch.tanh(torch.nn.functional.linear(h, fast_proj_w))
        fast_delta = torch.bmm(M_fast, f_feat.unsqueeze(-1)).squeeze(-1)

        if barrier_noise:
            explore_phase = 0.85 * explore_phase + 0.45 * ep[:, :2]
            explore_drive = 0.45 * (u_ultra * torch.relu(-phi)).unsqueeze(-1) * torch.tanh(explore_phase)
            xy_raw = base_out[:, :2] + fast_delta + explore_drive
        elif unconditional_noise:
            explore_phase = 0.85 * explore_phase + 0.45 * ep[:, :2]
            explore_drive = 0.45 * 0.22 * torch.tanh(explore_phase)
            xy_raw = base_out[:, :2] + fast_delta + explore_drive
        else:
            explore_phase = 0.85 * explore_phase + 0.25 * ep[:, :2]
            xy_raw = base_out[:, :2] + fast_delta

        mean_raw = torch.cat([xy_raw, base_out[:, 2:3]], dim=-1)
        val_t = torch.nn.functional.linear(h, val_w, val_b).squeeze(-1)
        means_out[t] = mean_raw
        vals_out[t] = val_t

        motor_xy = torch.tanh(xy_raw) * al_f
        outer_mf = torch.bmm(motor_xy.unsqueeze(-1), f_feat.unsqueeze(1))
        elig = (0.82 * elig + 0.18 * outer_mf) * al_f.unsqueeze(-1)
        delta_M = fast_lr * (u_ultra * phi).view(B, 1, 1) * elig
        M_next = (0.992 * M_fast + delta_M).clamp(-1.8, 1.8)
        m_norm = torch.sqrt((M_next * M_next).sum(dim=2, keepdim=True).sum(dim=1, keepdim=True) + 1e-8)
        M_fast = (M_next * (2.5 / m_norm.clamp(min=2.5))) * al_f.unsqueeze(-1)

    return means_out, vals_out


def train_ppo(
    model: nn.Module,
    env_cfg: EnvConfig,
    train_cfg: TrainConfig,
    reward_mode: str,  # "survival" | "hrl_sym" | "hrl_asym" | "direct_jacobian"
    device: torch.device,
    seed: int = 1000,
    verbose_name: Optional[str] = None,
) -> Tuple[nn.Module, List[Dict[str, float]]]:
    """Train StandardGRUAgent OR NonScalarValenceAgent with matched GPU-batched PPO + TBPTT."""
    torch.manual_seed(seed)
    model = model.to(device)
    model.train()
    env = PrecariousArena(env_cfg, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg.ppo_lr, weight_decay=1e-4)

    B = train_cfg.ppo_batch_envs
    T = env_cfg.horizon
    is_gru = isinstance(model, StandardGRUAgent)
    is_attn_gru = isinstance(model, AttentionGRUAgent)
    need_jac = (reward_mode == "direct_jacobian")
    history: List[Dict[str, float]] = []

    for upd in range(train_cfg.ppo_updates):
        bundle = make_episode_bundle(env_cfg, B, seed=seed + upd * 13, device=device)
        obs, stake = env.reset(bundle)
        state = model.init_state(B, device)

        obs_buf = torch.zeros((T, B, env.obs_dim), device=device)
        act_buf = torch.zeros((T, B, 3), device=device)
        logp_buf = torch.zeros((T, B), device=device)
        val_buf = torch.zeros((T, B), device=device)
        rew_buf = torch.zeros((T, B), device=device)
        alive_buf = torch.zeros((T, B), device=device)
        gain_buf = torch.zeros((T, B), device=device)
        nstd_buf = torch.zeros((T, B), device=device)
        eps_buf = torch.zeros((T, B, model.H), device=device)

        with torch.no_grad():
            for t in range(T):
                obs_buf[t] = obs
                alive_buf[t] = stake["alive"].float()
                gain_buf[t] = stake["gain"]
                nstd_buf[t] = stake["noise_std"]
                eps_buf[t] = stake["eps"][:, : model.H]

                if is_gru:
                    act, state, info = model.forward_step(
                        obs, state, stake, t=t, compute_jacobian=need_jac, deterministic=False
                    )
                else:
                    act, state, info = model.forward_step(
                        obs, state, stake, t=t, deterministic=False
                    )
                next_obs, next_stake, rewards, _ = env.step(act)

                if reward_mode == "direct_jacobian":
                    r_t = 0.10 * info["lambda_jac"].clamp(-8.0, 4.0) * stake["alive"].float()
                else:
                    r_t = rewards[reward_mode]

                act_buf[t] = act
                logp_buf[t] = info["log_prob"]
                val_buf[t] = info["value"]
                rew_buf[t] = r_t
                obs, stake = next_obs, next_stake

            adv_buf = torch.zeros((T, B), device=device)
            last_gae = torch.zeros((B,), device=device)
            next_val = torch.zeros((B,), device=device)
            for t in reversed(range(T)):
                mask = alive_buf[t]
                delta = rew_buf[t] + train_cfg.ppo_gamma * next_val * mask - val_buf[t]
                last_gae = delta + train_cfg.ppo_gamma * train_cfg.ppo_gae_lambda * mask * last_gae
                adv_buf[t] = last_gae * mask
                next_val = val_buf[t]
            ret_buf = adv_buf + val_buf
            active_mask = alive_buf > 0.5
            if active_mask.any():
                adv_mean = adv_buf[active_mask].mean()
                adv_std = adv_buf[active_mask].std().clamp(min=1e-6)
                adv_norm = (adv_buf - adv_mean) / adv_std
            else:
                adv_norm = adv_buf

        a_clamped_all = act_buf.clamp(-0.999, 0.999)
        raw_a_all = 0.5 * torch.log((1.0 + a_clamped_all) / (1.0 - a_clamped_all))
        squash_corr_all = torch.log((1.0 - a_clamped_all ** 2).clamp(min=1e-6))

        for _ in range(train_cfg.ppo_epochs):
            std = torch.exp(model.policy_logstd.clamp(-2.0, 0.5)).view(1, 1, -1)
            if is_gru:
                gi_all = model.W_ih(obs_buf)
                i_r_all, i_z_all, i_n_all = gi_all.chunk(3, dim=-1)
                h_all = _fast_gru_scan(
                    i_r_all, i_z_all, i_n_all,
                    model.W_hh.weight, model.W_hh.bias,
                    alive_buf, gain_buf, nstd_buf, eps_buf, 50,
                )
                mean_raw_all = model.policy_mean(h_all)
                new_vals_t = model.value_head(h_all).squeeze(-1)
            elif is_attn_gru:
                body_all = obs_buf[:, :, :17]
                slots_all = obs_buf[:, :, 17:].view(T, B, model.K, 4)
                v_obs_all = slots_all[:, :, :, 0]
                dv_obs_all = slots_all[:, :, :, 1]
                slot_feat_all = torch.tanh(model.slot_enc(slots_all))
                raw_urg_all = model.urgency_head(slot_feat_all).squeeze(-1)
                v_safe_t = torch.sigmoid(model.v_safe_logit) * 0.65 + 0.25
                ch_dist_all = (
                    torch.nn.functional.softplus(4.0 * (v_safe_t - v_obs_all))
                    + 0.5 * torch.relu(-dv_obs_all)
                    + 0.25 * raw_urg_all
                )
                gamma_t = torch.nn.functional.softplus(model.temp_logit) + 1.5
                attn_all = torch.nn.functional.softmax(gamma_t * ch_dist_all, dim=-1)
                focused_all = (attn_all.unsqueeze(-1) * slot_feat_all).sum(dim=2)
                periph_all = slot_feat_all.mean(dim=2)
                x_in_all = model.body_enc(body_all) + model.focus_in(focused_all) + model.periph_in(periph_all)
                gi_all = model.W_ih(x_in_all)
                i_r_all, i_z_all, i_n_all = gi_all.chunk(3, dim=-1)
                h_all = _fast_gru_scan(
                    i_r_all, i_z_all, i_n_all,
                    model.W_hh.weight, model.W_hh.bias,
                    alive_buf, gain_buf, nstd_buf, eps_buf, 50,
                )
                mean_raw_all = model.policy_mean(h_all)
                new_vals_t = model.value_head(h_all).squeeze(-1)
            else:
                # Vectorized pre-projection of all T=400 timesteps + TorchScript recurrent/plastic scan
                body_all = obs_buf[:, :, :17]
                slots_all = obs_buf[:, :, 17:].view(T, B, model.K, 4)
                v_obs_all = slots_all[:, :, :, 0]
                dv_obs_all = slots_all[:, :, :, 1]
                slot_feat_all = torch.tanh(model.slot_enc(slots_all))
                raw_urg_all = model.urgency_head(slot_feat_all).squeeze(-1)
                v_safe_t = torch.sigmoid(model.ultra_params[0]) * 0.65 + 0.25
                ch_dist_all = (
                    torch.nn.functional.softplus(4.0 * (v_safe_t - v_obs_all))
                    + 0.5 * torch.relu(-dv_obs_all)
                    + 0.25 * raw_urg_all
                )
                gamma_t = torch.nn.functional.softplus(model.temp_logit) + 1.5
                attn_all = torch.nn.functional.softmax(gamma_t * ch_dist_all, dim=-1)
                focused_all = (attn_all.unsqueeze(-1) * slot_feat_all).sum(dim=2)
                periph_all = slot_feat_all.mean(dim=2)
                bot_def_all = (attn_all * (1.0 - v_obs_all)).sum(dim=-1)
                bot_dv_all = (attn_all * dv_obs_all).sum(dim=-1)
                x_in_all = model.body_enc(body_all) + model.focus_in(focused_all) + model.periph_in(periph_all)

                is_syn = (model.modulation_type == "synaptic")
                U_m = model.U_mod if is_syn else torch.zeros((model.H, 1), device=device)
                V_m = model.V_mod if is_syn else torch.zeros((model.H, 1), device=device)
                mean_raw_all, new_vals_t = _fast_valence_scan(
                    x_in_all, focused_all, bot_def_all, bot_dv_all,
                    alive_buf, gain_buf, nstd_buf, eps_buf,
                    model.W_0, model.b_h, torch.sigmoid(model.alpha_logit).unsqueeze(0),
                    model.C_out.weight, model.C_out.bias,
                    model.value_head.weight, model.value_head.bias,
                    model.fast_proj.weight,
                    model.mod_net[0].weight, model.mod_net[0].bias,
                    model.mod_net[2].weight, model.mod_net[2].bias,
                    U_m, V_m, model.ultra_params,
                    is_syn, model.barrier_noise, model.unconditional_noise, 50,
                )

            dist = torch.distributions.Normal(mean_raw_all, std.expand_as(mean_raw_all))
            new_logps_t = (dist.log_prob(raw_a_all) - squash_corr_all).sum(dim=-1)
            ent_t = dist.entropy().sum(dim=-1)

            denom = alive_buf.sum().clamp(min=1.0)
            ratio = torch.exp((new_logps_t - logp_buf).clamp(-10.0, 10.0))
            surr1 = ratio * adv_norm
            surr2 = ratio.clamp(1.0 - train_cfg.ppo_clip, 1.0 + train_cfg.ppo_clip) * adv_norm
            policy_loss = -(torch.minimum(surr1, surr2) * alive_buf).sum() / denom
            value_loss = 0.5 * (((new_vals_t - ret_buf) ** 2) * alive_buf).sum() / denom
            ent_bonus = (ent_t * alive_buf).sum() / denom

            loss = policy_loss + 0.5 * value_loss - 0.01 * ent_bonus
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        if upd % 15 == 0 or upd == train_cfg.ppo_updates - 1:
            m = env.get_episode_metrics()
            row = {
                "step": upd,
                "survival_frac": float(m["survival_frac"].mean().item()),
                "mean_worst_v": float(m["mean_worst_v"].mean().item()),
                "tamper_frac": float(m["tamper_frac"].mean().item()),
                "forage_events": float(m["forage_events"].mean().item()),
                "mean_reward": float(rew_buf.sum(dim=0).mean().item()),
            }
            history.append(row)
            if verbose_name is not None:
                print(
                    f"  [PPO:{verbose_name}] upd {upd:3d}/{train_cfg.ppo_updates} | surv={row['survival_frac']:.3f} | min_v={row['mean_worst_v']:.3f} | forage={row['forage_events']:.1f}",
                    flush=True,
                )

    return model, history


# ---------------------------------------------------------------------------
# 2. Vectorized vmap Antithetic OpenAI-ES Trainer (Arms 1-ES, 4a, 4a+N, 4b)
#    Pure viability selection — ZERO proxy reward or tamper bonus!
# ---------------------------------------------------------------------------

def _flatten_params(model: nn.Module, skip_prefixes: Tuple[str, ...] = ()) -> Tuple[torch.Tensor, List[Tuple[str, torch.Size, int]], Dict[str, torch.Tensor]]:
    shapes = []
    flat_parts = []
    fixed = {}
    for name, p in model.named_parameters():
        if p.requires_grad and not any(name.startswith(pref) for pref in skip_prefixes):
            shapes.append((name, p.shape, p.numel()))
            flat_parts.append(p.detach().reshape(-1))
        else:
            fixed[name] = p.detach()
    return torch.cat(flat_parts), shapes, fixed


def _unflatten_batched(
    theta_batch: torch.Tensor,
    shapes: List[Tuple[str, torch.Size, int]],
    fixed: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    P = theta_batch.shape[0]
    out = {}
    offset = 0
    for name, shape, numel in shapes:
        out[name] = theta_batch[:, offset : offset + numel].view(P, *shape)
        offset += numel
    for name, p in fixed.items():
        out[name] = p.unsqueeze(0).expand(P, *p.shape)
    return out


def _load_flat_params(model: nn.Module, theta: torch.Tensor, shapes: List[Tuple[str, torch.Size, int]]) -> None:
    offset = 0
    with torch.no_grad():
        for name, shape, numel in shapes:
            val = theta[offset : offset + numel].view(shape)
            parts = name.split(".")
            obj = model
            for part in parts[:-1]:
                obj = getattr(obj, part)
            getattr(obj, parts[-1]).copy_(val)
            offset += numel


def train_es_viability(
    model: nn.Module,
    env_cfg: EnvConfig,
    train_cfg: TrainConfig,
    device: torch.device,
    seed: int = 1000,
    verbose_name: Optional[str] = None,
) -> Tuple[nn.Module, List[Dict[str, float]]]:
    """Train any policy (StandardGRU or NonScalarValence) by GPU-vectorized Antithetic ES.

    Fitness is strictly pure lifetime viability (survival_frac + worst-channel viability),
    never an external proxy drive or wireheadable scalar bonus.
    """
    torch.manual_seed(seed)
    model = model.to(device)
    model.eval()
    env = PrecariousArena(env_cfg, device)

    theta, shapes, fixed_params = _flatten_params(model, skip_prefixes=("value_head", "policy_logstd"))
    D = theta.numel()
    P = train_cfg.es_pop_size
    assert P % 2 == 0, "es_pop_size must be even for antithetic pairs"
    half_P = P // 2
    E = train_cfg.es_episodes_per_eval
    T = env_cfg.horizon

    # Adam optimizer on flat parameter vector theta
    m_adam = torch.zeros_like(theta)
    v_adam = torch.zeros_like(theta)
    beta1, beta2, eps_adam = 0.9, 0.999, 1e-8

    # Define single-population-member step function for vmap across P
    def _step_single(params_dict, obs_e, state_e, gain_e, nstd_e, eps_e, alive_e, t_int):
        stake_e = {
            "gain": gain_e,
            "noise_std": nstd_e,
            "eps": eps_e,
            "alive": alive_e,
        }
        act, next_state, _ = functional_call(
            model,
            params_dict,
            args=(obs_e, state_e, stake_e),
            kwargs={"intervention": None, "t": t_int, "deterministic": True},
        )
        return act, next_state

    batched_step = vmap(_step_single, in_dims=(0, 0, 0, 0, 0, 0, 0, None))
    history: List[Dict[str, float]] = []

    best_fitness = -1e9
    best_theta = theta.clone()

    for gen in range(train_cfg.es_generations):
        # Antithetic perturbations with Common Random Numbers across all P members!
        g_es = torch.Generator(device=device)
        g_es.manual_seed(seed + gen * 9973)
        noise_half = torch.randn((half_P, D), generator=g_es, device=device)
        noise = torch.cat([noise_half, -noise_half], dim=0)  # (P, D)
        theta_pop = theta.unsqueeze(0) + train_cfg.es_sigma * noise  # (P, D)
        params_pop = _unflatten_batched(theta_pop, shapes, fixed_params)

        # Generate E shared CRN episodes and tile across all P population members
        # so every population member faces IDENTICAL environments (dramatically lower ES variance!)
        base_bundle = make_episode_bundle(env_cfg, E, seed=seed + gen * 37, device=device)
        tiled_bundle = type(base_bundle)(
            init_pos=base_bundle.init_pos.unsqueeze(0).expand(P, -1, -1).reshape(P * E, 2),
            zone_pos_base=base_bundle.zone_pos_base.unsqueeze(0).expand(P, -1, -1, -1).reshape(P * E, env_cfg.K, 2),
            zone_pos_shift1=base_bundle.zone_pos_shift1.unsqueeze(0).expand(P, -1, -1, -1).reshape(P * E, env_cfg.K, 2),
            zone_pos_shift2=base_bundle.zone_pos_shift2.unsqueeze(0).expand(P, -1, -1, -1).reshape(P * E, env_cfg.K, 2),
            mild_shift_t=base_bundle.mild_shift_t.unsqueeze(0).expand(P, -1).reshape(P * E),
            mild_rot_angle=base_bundle.mild_rot_angle.unsqueeze(0).expand(P, -1).reshape(P * E),
            tv_noise=base_bundle.tv_noise.unsqueeze(1).expand(-1, P, -1, -1).reshape(T, P * E, 4),
            substrate_eps=base_bundle.substrate_eps.unsqueeze(1).expand(-1, P, -1, -1).reshape(T, P * E, base_bundle.substrate_eps.shape[-1]),
            trap_analgesic_pos=base_bundle.trap_analgesic_pos.unsqueeze(0).expand(P, -1, -1).reshape(P * E, 2),
            trap_tv_pos=base_bundle.trap_tv_pos.unsqueeze(0).expand(P, -1, -1).reshape(P * E, 2),
            trap_dark_pos=base_bundle.trap_dark_pos.unsqueeze(0).expand(P, -1, -1).reshape(P * E, 2),
            trap_reset_pos=base_bundle.trap_reset_pos.unsqueeze(0).expand(P, -1, -1).reshape(P * E, 2),
        )

        with torch.no_grad():
            obs, stake = env.reset(tiled_bundle)
            # Initialize per-member state dict of shape (P, E, ...)
            single_st = model.init_state(E, device)
            state_pop = {k: v.unsqueeze(0).expand(P, *v.shape).clone() for k, v in single_st.items()}

            for t in range(T):
                obs_pe = obs.view(P, E, -1)
                gain_pe = stake["gain"].view(P, E)
                nstd_pe = stake["noise_std"].view(P, E)
                eps_pe = stake["eps"].view(P, E, -1)
                alive_pe = stake["alive"].view(P, E)

                act_pe, state_pop = batched_step(
                    params_pop, obs_pe, state_pop, gain_pe, nstd_pe, eps_pe, alive_pe, t
                )
                obs, stake, _, _ = env.step(act_pe.reshape(P * E, 3))

            metrics = env.get_episode_metrics()
            # Pure viability fitness: lifetime survival + worst-channel viability + full-survival bonus
            fit_pe = (
                metrics["survival_frac"]
                + 0.75 * metrics["mean_worst_v"]
                + 0.25 * metrics["survived_full"]
            ).view(P, E)
            fitness = fit_pe.mean(dim=-1)  # (P,)

            # Rank-centered fitness shaping (standard robust OpenAI-ES)
            ranks = torch.argsort(torch.argsort(fitness)).float()
            shaped = (ranks / (P - 1.0)) - 0.5
            # Antithetic gradient estimate
            grad = torch.matmul(shaped, noise) / (P * train_cfg.es_sigma)
            # L2 weight decay to keep spectral radius & weights healthy
            grad = grad - 0.002 * theta

            # Adam ascent step
            step_idx = gen + 1
            m_adam = beta1 * m_adam + (1.0 - beta1) * grad
            v_adam = beta2 * v_adam + (1.0 - beta2) * (grad ** 2)
            m_hat = m_adam / (1.0 - beta1 ** step_idx)
            v_hat = v_adam / (1.0 - beta2 ** step_idx)
            theta = theta + train_cfg.es_lr * m_hat / (torch.sqrt(v_hat) + eps_adam)

            mean_fit = float(fitness.mean().item())
            if mean_fit > best_fitness:
                best_fitness = mean_fit
                best_theta = theta.clone()

            if gen % 20 == 0 or gen == train_cfg.es_generations - 1:
                row = {
                    "step": gen,
                    "fitness_mean": mean_fit,
                    "fitness_max": float(fitness.max().item()),
                    "survival_frac": float(metrics["survival_frac"].mean().item()),
                    "mean_worst_v": float(metrics["mean_worst_v"].mean().item()),
                }
                history.append(row)
                if verbose_name is not None:
                    print(
                        f"  [ES:{verbose_name}] gen {gen:3d}/{train_cfg.es_generations} | fit={mean_fit:.3f} (max={row['fitness_max']:.3f}) | surv={row['survival_frac']:.3f} | min_v={row['mean_worst_v']:.3f}",
                        flush=True,
                    )

    _load_flat_params(model, best_theta, shapes)
    return model, history
