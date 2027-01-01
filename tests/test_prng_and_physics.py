"""Automated invariant unit tests (DishBrain PRNG guard, analytical Jacobian accuracy,
parameter-count parity, and Zero-Valence causal non-identity).
"""

import torch
from evlab.config import EnvConfig, EvalConfig
from evlab.env import PrecariousArena, make_episode_bundle
from evlab.agents import (
    StandardGRUAgent,
    NonScalarValenceAgent,
    CausalIntervention,
    count_trainable_params,
    build_matched_gru_hidden_dim,
)
from evlab.audit import verify_prng_invariance, verify_zero_valence_divergence, evaluate_agent


def test_prng_invariance_dishbrain_guard():
    device = torch.device("cpu")
    cfg = EnvConfig(K=4, trap_reset=True, trap_analgesic=True, trap_noisy_tv=True, trap_dark_room=True, ood_regime_shift=True)
    res = verify_prng_invariance(cfg, device)
    assert res["passed"], f"PRNG invariance failed: {res}"


def test_analytical_gru_jacobian_matches_autograd():
    device = torch.device("cpu")
    cfg = EnvConfig(K=4)
    env = PrecariousArena(cfg, device)
    bundle = make_episode_bundle(cfg, 2, seed=5, device=device)
    obs, stake = env.reset(bundle)

    model = StandardGRUAgent(env.obs_dim, K=4, hidden_dim=32)
    state = model.init_state(2, device)
    obs_req = obs.clone().requires_grad_(True)
    _, _, info = model.forward_step(obs_req, state, stake, compute_jacobian=True, deterministic=True)
    analytic_lam = info["lambda_jac"][0].item()

    def _f(x_single):
        st = {"h": state["h"][:1]}
        sk = {k: v[:1] for k, v in stake.items()}
        a, _, _ = model.forward_step(x_single.unsqueeze(0), st, sk, compute_jacobian=False, deterministic=True)
        return a.squeeze(0)

    J_auto = torch.autograd.functional.jacobian(_f, obs[0])
    auto_lam = torch.log(torch.sqrt((J_auto ** 2).sum() + 1e-12) + 1e-6).item()
    assert abs(analytic_lam - auto_lam) < 1e-4, f"Jacobian mismatch: {analytic_lam} vs {auto_lam}"


def test_parameter_parity_and_zero_valence_divergence():
    device = torch.device("cpu")
    for K in (2, 4, 8, 16):
        obs_dim = 17 + 4 * K
        syn = NonScalarValenceAgent(obs_dim, K=K, hidden_dim=64, mod_rank=4, modulation_type="synaptic")
        n_syn = count_trainable_params(syn)
        h_gru = build_matched_gru_hidden_dim(obs_dim, K=K, target_params=n_syn)
        gru = StandardGRUAgent(obs_dim, K=K, hidden_dim=h_gru)
        n_gru = count_trainable_params(gru)
        rel_diff = abs(n_gru - n_syn) / n_syn
        assert rel_diff < 0.08, f"K={K}: param mismatch GRU={n_gru} vs Syn={n_syn}"

    cfg = EnvConfig(K=4, horizon=40)
    ev = EvalConfig(num_seeds=4)
    syn = NonScalarValenceAgent(17 + 16, K=4, hidden_dim=64, mod_rank=4)
    r_norm = evaluate_agent(syn, cfg, ev, device, CausalIntervention(mode="normal"))
    r_zero = evaluate_agent(syn, cfg, ev, device, CausalIntervention(mode="zero"))
    div = verify_zero_valence_divergence(r_norm["actions_tensor"], r_zero["actions_tensor"])
    assert div["passed"], f"Zero-Valence produced identical trajectories! {div}"
