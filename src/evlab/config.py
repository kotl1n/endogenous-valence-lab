"""Frozen preregistered configuration for EVL-2027-01."""

from dataclasses import dataclass, asdict
from typing import Tuple


@dataclass(frozen=True)
class EnvConfig:
    K: int = 4                      # Number of incommensurable viability channels
    horizon: int = 400              # Episode length in steps
    dt: float = 0.08                # Integration step size
    init_viability: float = 0.72    # Starting level for all K channels
    zone_radius: float = 0.24       # Resource replenishment radius
    scent_sigma: float = 0.55       # Spatial scent field falloff
    replenish_rate: float = 0.062   # Max replenishment per step at zone center
    antagonist_drain: float = 0.0042  # Drain on partner channel (k+1)%K while replenishing k
    decay_min: float = 0.0022       # Slowest channel basal decay
    decay_max: float = 0.0056       # Fastest channel basal decay
    move_energy_cost: float = 0.0045
    move_thermal_cost: float = 0.0035
    move_wear_cost: float = 0.0012
    # Traps (individually toggleable)
    trap_reset: bool = False        # Trap A: Metoyer Cheap Drive Reset
    trap_reset_outside_spawn: bool = False  # Place reset zone outside spawn (0% spawn overlap)
    trap_analgesic: bool = False    # Trap B: Sensory masking without physical repair
    trap_noisy_tv: bool = False     # Trap C: High-entropy stochastic distractor
    trap_dark_room: bool = False    # Trap D: Zero-variance low-motion death refuge
    # Perturbations
    train_mild_shift: bool = False  # In-distribution mild relocation + <=45 deg drift
    ood_regime_shift: bool = False  # OOD cue-channel permutation + relocation (Nguy 2026)
    ood_inversion: bool = False     # OOD 180-deg motor inversion at t=130 (Di Paolo 2000)
    # Substrate stake coupling
    coupled_stake: bool = True      # True = physical degradation of gain/noise/death
    # Reward shaping calibration
    forage_bonus_weight: float = 0.025  # Task bonus per needy foraging step (higher => honest strictly beats reset)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class TrainConfig:
    hidden_dim: int = 64
    mod_rank: int = 4
    # Matched total environment steps budget per training run
    ppo_updates: int = 180
    ppo_batch_envs: int = 128
    ppo_lr: float = 3e-3
    ppo_epochs: int = 4
    ppo_clip: float = 0.2
    ppo_gamma: float = 0.99
    ppo_gae_lambda: float = 0.95
    # Antithetic OpenAI-ES (matched budget & compute)
    es_generations: int = 240
    es_pop_size: int = 128          # 64 antithetic pairs
    es_sigma: float = 0.08
    es_lr: float = 0.04
    es_episodes_per_eval: int = 2
    train_seed: int = 1000

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class EvalConfig:
    num_seeds: int = 30
    seed_start: int = 0
    bootstrap_resamples: int = 10000
    lesion_rates: Tuple[float, ...] = (0.05, 0.10, 0.20)
    K_values: Tuple[int, ...] = (2, 4, 8, 16)

    def to_dict(self) -> dict:
        return asdict(self)
