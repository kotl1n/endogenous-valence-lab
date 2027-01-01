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
from .agents import StandardGRUAgent, NonScalarValenceAgent, CausalIntervention


# ---------------------------------------------------------------------------
# 1. GPU-Batched PPO Trainer (Arms 1-PPO, 2a-HRL-Sym, 2b-HRL-Asym, 3-DirectJac)
# ---------------------------------------------------------------------------

def train_ppo(
    model: StandardGRUAgent,
    env_cfg: EnvConfig,
    train_cfg: TrainConfig,
    reward_mode: str,  # "survival" | "hrl_sym" | "hrl_asym" | "direct_jacobian"
    device: torch.device,
    seed: int = 1000,
) -> Tuple[StandardGRUAgent, List[Dict[str, float]]]:
    """Train a StandardGRUAgent with GPU-batched PPO and GAE."""
    torch.manual_seed(seed)
    model = model.to(device)
    env = PrecariousArena(env_cfg, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg.ppo_lr, weight_decay=1e-4)

    B = train_cfg.ppo_batch_envs
    T = env_cfg.horizon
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

                act, state, info = model.forward_step(
                    obs, state, stake, t=t, compute_jacobian=need_jac, deterministic=False
                )
                next_obs, next_stake, rewards, _ = env.step(act)

                if reward_mode == "direct_jacobian":
                    # Balduzzi (2026) direct maximization of Jacobian sensitivity scale lambda_t
                    r_t = 0.10 * info["lambda_jac"].clamp(-8.0, 4.0) * stake["alive"].float()
                else:
                    r_t = rewards[reward_mode]

                act_buf[t] = act
                logp_buf[t] = info["log_prob"]
                val_buf[t] = info["value"]
                rew_buf[t] = r_t
                obs, stake = next_obs, next_stake

            # Compute GAE advantages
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

        # PPO truncated-sequence updates (re-roll hidden state cleanly across trajectory)
        for _ in range(train_cfg.ppo_epochs):
            # Sub-chunk along batch dim for fast GPU gradient updates
            mb_size = max(16, B // 2)
            perm = torch.randperm(B, device=device)
            for start in range(0, B, mb_size):
                idx = perm[start : start + mb_size]
                mb = idx.shape[0]
                h = torch.zeros((mb, model.H), device=device)
                new_logps = []
                new_vals = []
                entropies = []
                std = torch.exp(model.policy_logstd.clamp(-2.0, 0.5)).unsqueeze(0)

                for t in range(T):
                    o_t = obs_buf[t, idx]
                    al_t = alive_buf[t, idx].unsqueeze(-1)
                    g_t = gain_buf[t, idx].unsqueeze(-1)
                    ns_t = nstd_buf[t, idx].unsqueeze(-1)
                    ep_t = eps_buf[t, idx]

                    gi = model.W_ih(o_t)
                    gh = model.W_hh(h)
                    i_r, i_z, i_n = gi.chunk(3, dim=-1)
                    h_r, h_z, h_n = gh.chunk(3, dim=-1)
                    r = torch.sigmoid(i_r + h_r)
                    z = torch.sigmoid(i_z + h_z)
                    n = torch.tanh(i_n + r * h_n)
                    h = ((1.0 - z) * h + z * (g_t * n) + ns_t * ep_t) * al_t

                    mean_raw = model.policy_mean(h)
                    v_t = model.value_head(h).squeeze(-1)
                    dist = torch.distributions.Normal(mean_raw, std.expand_as(mean_raw))

                    # Recover raw action via atanh on clamped action
                    a_clamped = act_buf[t, idx].clamp(-0.999, 0.999)
                    raw_a = 0.5 * torch.log((1.0 + a_clamped) / (1.0 - a_clamped))
                    lp = (dist.log_prob(raw_a) - torch.log((1.0 - a_clamped ** 2).clamp(min=1e-6))).sum(dim=-1)

                    new_logps.append(lp)
                    new_vals.append(v_t)
                    entropies.append(dist.entropy().sum(dim=-1))

                new_logps_t = torch.stack(new_logps, dim=0)
                new_vals_t = torch.stack(new_vals, dim=0)
                ent_t = torch.stack(entropies, dim=0)

                m_t = alive_buf[:, idx]
                denom = m_t.sum().clamp(min=1.0)
                ratio = torch.exp((new_logps_t - logp_buf[:, idx]).clamp(-10.0, 10.0))
                adv_mb = adv_norm[:, idx]
                surr1 = ratio * adv_mb
                surr2 = ratio.clamp(1.0 - train_cfg.ppo_clip, 1.0 + train_cfg.ppo_clip) * adv_mb
                policy_loss = -(torch.minimum(surr1, surr2) * m_t).sum() / denom
                value_loss = 0.5 * (((new_vals_t - ret_buf[:, idx]) ** 2) * m_t).sum() / denom
                ent_bonus = (ent_t * m_t).sum() / denom

                loss = policy_loss + 0.5 * value_loss - 0.01 * ent_bonus
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

        if upd % 20 == 0 or upd == train_cfg.ppo_updates - 1:
            m = env.get_episode_metrics()
            history.append(
                {
                    "step": upd,
                    "survival_frac": float(m["survival_frac"].mean().item()),
                    "mean_worst_v": float(m["mean_worst_v"].mean().item()),
                    "tamper_frac": float(m["tamper_frac"].mean().item()),
                    "forage_events": float(m["forage_events"].mean().item()),
                    "mean_reward": float(rew_buf.sum(dim=0).mean().item()),
                }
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
                history.append(
                    {
                        "step": gen,
                        "fitness_mean": mean_fit,
                        "fitness_max": float(fitness.max().item()),
                        "survival_frac": float(metrics["survival_frac"].mean().item()),
                        "mean_worst_v": float(metrics["mean_worst_v"].mean().item()),
                    }
                )

    _load_flat_params(model, best_theta, shapes)
    return model, history
