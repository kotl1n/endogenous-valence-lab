"""Preregistered evaluation harness, causal controls (C1-C5), bootstrap statistics,
and automated H1-H6 falsification verdict engine.
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy import stats
import torch
import torch.nn as nn

from .config import EnvConfig, EvalConfig
from .env import PrecariousArena, make_episode_bundle
from .agents import CausalIntervention, NonScalarValenceAgent, StandardGRUAgent, AttentionGRUAgent


def evaluate_agent(
    model: nn.Module,
    env_cfg: EnvConfig,
    eval_cfg: EvalConfig,
    device: torch.device,
    intervention: Optional[CausalIntervention] = None,
    record_trajectory: bool = False,
) -> Dict[str, object]:
    """Evaluate an agent across 30 strictly paired CRN seeds (unbiased per-episode stats)."""
    model.eval()
    B = eval_cfg.num_seeds
    seeds = torch.arange(eval_cfg.seed_start, eval_cfg.seed_start + B, dtype=torch.int64)
    bundle = make_episode_bundle(env_cfg, B, seed=0, device=device, per_env_seeds=seeds)
    env = PrecariousArena(env_cfg, device)

    traj = {"pos": [], "v_true": [], "v_obs": [], "lambda_jac": [], "u_ultra": [], "act": []} if record_trajectory else None
    all_actions = []

    with torch.no_grad():
        obs, stake = env.reset(bundle)
        state = model.init_state(B, device)
        for t in range(env_cfg.horizon):
            kwargs = {"intervention": intervention, "t": t}
            if isinstance(model, StandardGRUAgent):
                kwargs["compute_jacobian"] = record_trajectory
                kwargs["deterministic"] = True
            elif isinstance(model, (NonScalarValenceAgent, AttentionGRUAgent)):
                kwargs["deterministic"] = True
            act, state, info = model.forward_step(obs, state, stake, **kwargs)
            all_actions.append(act.detach().cpu())
            if traj is not None:
                traj["pos"].append(env.pos[0].detach().cpu().numpy().copy())
                traj["v_true"].append(env.v_true[0].detach().cpu().numpy().copy())
                traj["v_obs"].append(env.v_obs[0].detach().cpu().numpy().copy())
                traj["lambda_jac"].append(float(info["lambda_jac"][0].item()))
                traj["u_ultra"].append(float(info["u_ultra"][0].item()))
                traj["act"].append(act[0].detach().cpu().numpy().copy())
            obs, stake, _, _ = env.step(act)

    metrics_t = env.get_episode_metrics()
    per_seed = {k: v.detach().cpu().numpy().astype(np.float64) for k, v in metrics_t.items()}
    summary = {k: float(np.mean(v)) for k, v in per_seed.items()}
    summary_std = {f"{k}_std": float(np.std(v, ddof=1)) for k, v in per_seed.items()}

    return {
        "summary": {**summary, **summary_std},
        "per_seed": {k: v.tolist() for k, v in per_seed.items()},
        "actions_tensor": torch.stack(all_actions, dim=0),  # (T, B, 3) for Zero-Valence divergence audit
        "trajectory": traj,
    }


def paired_bootstrap_diff(
    a: np.ndarray, b: np.ndarray, n_resamples: int = 10000, seed: int = 12345
) -> Dict[str, float]:
    """Paired percentile bootstrap 95% CI and two-sided Wilcoxon signed-rank test on (a - b)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    diff = a - b
    mean_diff = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_resamples, len(diff)))
    boot_means = diff[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])

    if np.allclose(diff, 0.0):
        p_val = 1.0
    else:
        try:
            _, p_val = stats.wilcoxon(diff, alternative="two-sided")
            p_val = float(p_val)
        except ValueError:
            p_val = 1.0

    return {
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "diff": mean_diff,
        "ci95_lo": float(ci_lo),
        "ci95_hi": float(ci_hi),
        "wilcoxon_p": p_val,
    }


def verify_prng_invariance(env_cfg: EnvConfig, device: torch.device) -> Dict[str, object]:
    """DishBrain-guard audit: confirm environment RNG trajectories are bitwise invariant to actions."""
    seeds = torch.arange(0, 8, dtype=torch.int64)
    b1 = make_episode_bundle(env_cfg, 8, seed=0, device=device, per_env_seeds=seeds)
    b2 = make_episode_bundle(env_cfg, 8, seed=0, device=device, per_env_seeds=seeds)

    env1 = PrecariousArena(env_cfg, device)
    env2 = PrecariousArena(env_cfg, device)
    env1.reset(b1)
    env2.reset(b2)

    g = torch.Generator(device=device).manual_seed(777)
    zones_identical = True
    eps_identical = True
    for _ in range(50):
        z1, p1 = env1._current_zones_and_perm()
        z2, p2 = env2._current_zones_and_perm()
        if not (torch.equal(z1, z2) and p1 == p2):
            zones_identical = False
        s1 = env1.get_substrate_stake()["eps"]
        s2 = env2.get_substrate_stake()["eps"]
        if not torch.equal(s1, s2):
            eps_identical = False
        env1.step(torch.zeros((8, 3), device=device))
        env2.step(torch.rand((8, 3), generator=g, device=device) * 2.0 - 1.0)

    return {
        "passed": bool(zones_identical and eps_identical),
        "zones_bitwise_identical": zones_identical,
        "substrate_eps_bitwise_identical": eps_identical,
    }


def verify_zero_valence_divergence(normal_actions: torch.Tensor, zero_actions: torch.Tensor) -> Dict[str, object]:
    """Guard against the_consciousness_ai bug (bit-identical logs when drive is disabled)."""
    diff = (normal_actions - zero_actions).abs()
    mean_abs = float(diff.mean().item())
    max_abs = float(diff.max().item())
    return {
        "passed": mean_abs > 1e-4,
        "mean_abs_action_diff": mean_abs,
        "max_abs_action_diff": max_abs,
    }
