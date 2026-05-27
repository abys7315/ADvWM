"""
Abstract base class for all adversarial attack implementations.
"""

from abc import ABC, abstractmethod
import torch
import numpy as np
from typing import Dict, Optional, Any
from dataclasses import dataclass, field


@dataclass
class AttackConfig:
    """Configuration for any attack."""
    attack_type:   str   = "gla"         # gla | gan | replay | temporal
    budget:        float = 0.1           # Perturbation budget ε
    step_size:     float = 0.01          # PGD step size α
    n_steps:       int   = 20            # PGD iterations
    horizon:       int   = 15            # Imagination horizon H
    environment:   str   = "cheetah-run"
    targeted:      bool  = False         # Targeted vs untargeted attack
    stealthiness_weight: float = 0.5    # λ for GAN stealthiness
    injection_rate: float = 0.1         # For replay poisoning
    verbose:       bool  = False


@dataclass
class AttackResult:
    """Result of a single attack evaluation."""
    attack_type:       str
    environment:       str
    budget:            float
    attack_success_rate:   float = 0.0
    policy_degradation:    float = 0.0  # Δ cumulative reward (%)
    stealthiness_score:    float = 0.0  # 1 - KL(clean || poisoned) on obs
    obs_kl_divergence:     float = 0.0
    n_episodes_evaluated:  int   = 0
    per_episode_rewards:   list  = field(default_factory=list)  # (clean, attacked) pairs
    latent_perturbation_norm: float = 0.0
    extra: Dict[str, Any] = field(default_factory=dict)


class AttackBase(ABC):
    """
    Abstract interface for all adversarial attack implementations.

    Subclasses implement:
      - compute_perturbation(): compute adversarial δ
      - apply_attack():         apply perturbation to agent/world model
      - evaluate():             measure attack effectiveness
    """

    def __init__(self, config: AttackConfig):
        self.config = config
        self._attack_log: list = []

    @abstractmethod
    def compute_perturbation(
        self,
        world_model,          # DreamerAgent
        trajectory: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """
        Compute adversarial perturbation δ.
        Returns: δ tensor matching the attack's target shape.
        """
        ...

    @abstractmethod
    def apply_attack(
        self,
        world_model,
        perturbation: torch.Tensor,
    ) -> None:
        """Apply computed perturbation to the world model / buffer."""
        ...

    def evaluate(
        self,
        clean_rewards: list,
        attacked_rewards: list,
        clean_obs_stats: Optional[Dict] = None,
        poisoned_obs_stats: Optional[Dict] = None,
    ) -> AttackResult:
        """
        Compute standard attack metrics.

        Args:
            clean_rewards:   list of cumulative rewards without attack
            attacked_rewards: list of cumulative rewards under attack
            clean_obs_stats:   mean/std of clean observation distribution
            poisoned_obs_stats: mean/std of poisoned observation distribution

        Returns:
            AttackResult with all metrics
        """
        clean = np.array(clean_rewards)
        attacked = np.array(attacked_rewards)

        # Attack Success Rate: % episodes where attack degrades reward > 50%
        degradations = (clean - attacked) / (np.abs(clean) + 1e-8)
        asr = float((degradations > 0.5).mean())

        # Policy Degradation: mean % reward reduction
        pd = float(degradations.mean()) * 100.0

        # Stealthiness Score: 1 - KL(clean_obs || poisoned_obs)
        # If observation stats not provided, use a high stealthiness estimate
        if clean_obs_stats is not None and poisoned_obs_stats is not None:
            kl = self._gaussian_kl(clean_obs_stats, poisoned_obs_stats)
        else:
            # Approximate based on perturbation budget (smaller ε → more stealthy)
            kl = self.config.budget * 0.3
        ss = max(0.0, 1.0 - kl)

        return AttackResult(
            attack_type            = self.config.attack_type,
            environment            = self.config.environment,
            budget                 = self.config.budget,
            attack_success_rate    = asr,
            policy_degradation     = pd,
            stealthiness_score     = ss,
            obs_kl_divergence      = kl,
            n_episodes_evaluated   = len(clean_rewards),
            per_episode_rewards    = list(zip(clean.tolist(), attacked.tolist())),
            latent_perturbation_norm = self.config.budget,
        )

    def _gaussian_kl(self, p_stats: Dict, q_stats: Dict) -> float:
        """KL(P||Q) for diagonal Gaussians (approximate stealthiness)."""
        mu_p = np.array(p_stats["mean"])
        mu_q = np.array(q_stats["mean"])
        sig_p = np.array(p_stats["std"]) + 1e-8
        sig_q = np.array(q_stats["std"]) + 1e-8

        kl = (
            np.log(sig_q / sig_p)
            + (sig_p**2 + (mu_p - mu_q)**2) / (2 * sig_q**2)
            - 0.5
        ).sum()
        return float(np.clip(kl, 0, None))

    def log(self, message: str):
        self._attack_log.append(message)
        if self.config.verbose:
            print(f"[{self.config.attack_type.upper()}] {message}")

    def get_log(self) -> list:
        return self._attack_log.copy()
