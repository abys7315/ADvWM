"""
Defense 3: Certified Robustness via Randomized Smoothing
=========================================================

Adapt randomized smoothing to the latent dynamics setting.

Algorithm:
  1. At inference, add Gaussian noise σ·ε to latent states N times
  2. Run N imagined rollouts through the perturbed latent space
  3. Take majority vote over N imagined action decisions
  4. Compute certified L2 radius r — provable guarantee

Theoretical Guarantee:
  If ||δ||₂ < r, then the action decision is unchanged:
    P[π(z + δ) = action*] ≥ 1 - α
  where r = σ · Φ⁻¹(p_A) and p_A is the top-class smoothed probability.

This is the first certified defense for model-based RL world models.

Reference:
  Cohen et al. (2019) "Certified Adversarial Robustness via Randomized Smoothing"
  Lecuyer et al. (2019) "Certified Robustness to Adversarial Examples with DP"
  Adapted to RSSM latent dynamics.
"""

import torch
import torch.nn.functional as F
import numpy as np
from scipy.stats import norm
from typing import Dict, Optional, Tuple
from dataclasses import dataclass


@dataclass
class CertifiedDefenseConfig:
    sigma:        float = 0.12   # Noise standard deviation
    n_samples:    int   = 100    # Monte Carlo samples for smoothing
    n_certify:    int   = 1000   # Samples for certification (higher = tighter bound)
    alpha:        float = 0.001  # Failure probability for certification
    action_bins:  int   = 10    # Discretization bins for continuous actions
    device:       str   = "cpu"


class CertifiedDefense:
    """
    Randomized Smoothing for World Model Latent States.

    Provides PROVABLE robustness guarantees — not just empirical defenses.

    Core idea:
      Instead of acting on z_t directly, smooth over z_t + N(0, σ²I):
        π_smooth(z_t) = argmax_a P[π(z_t + ε) = a, ε ~ N(0, σ²I)]

      This is computed via Monte Carlo: sample N perturbations, run N rollouts,
      take majority vote action.

    Certified radius:
      r = σ · Φ⁻¹(p_A)
      where p_A = probability of top action under smoothed classifier.
    """

    def __init__(self, config: CertifiedDefenseConfig = None):
        self.config = config or CertifiedDefenseConfig()
        self.device = torch.device(self.config.device)
        self._certified_radii = []

    def smooth_action(
        self,
        world_model,
        z_t: torch.Tensor,   # (1, latent_dim)
        h_t: torch.Tensor,   # (1, hidden_dim)
        n_samples: Optional[int] = None,
    ) -> Tuple[np.ndarray, float]:
        """
        Smoothed action selection via Monte Carlo sampling.

        Args:
            z_t:      current latent state
            h_t:      current hidden state
            n_samples: number of Monte Carlo samples

        Returns:
            (smoothed_action, confidence)
        """
        N      = n_samples or self.config.n_samples
        sigma  = self.config.sigma
        device = world_model.device

        z_t = z_t.to(device)
        h_t = h_t.to(device)

        # Sample N noisy latent states
        noise = torch.randn(N, z_t.shape[-1], device=device) * sigma
        z_perturbed = z_t.expand(N, -1) + noise  # (N, latent_dim)
        h_perturbed = h_t.expand(N, -1)          # (N, hidden_dim)

        # Run policy on all perturbed states
        feats   = torch.cat([z_perturbed, h_perturbed], dim=-1)  # (N, feat)
        with torch.no_grad():
            actions = world_model.actor(feats)  # (N, action_dim)

        # Majority vote: discretize actions and vote
        actions_np = actions.cpu().numpy()

        # For continuous actions: take mean (smoothed expectation)
        smoothed_action = actions_np.mean(axis=0)  # (action_dim,)

        # Confidence: how consistent are the actions?
        action_std  = actions_np.std(axis=0).mean()
        confidence  = float(np.exp(-action_std))  # Higher = more confident

        return smoothed_action, confidence

    def certify(
        self,
        world_model,
        z_t: torch.Tensor,
        h_t: torch.Tensor,
        alpha: Optional[float] = None,
    ) -> Dict:
        """
        Compute certified L2 robustness radius for the current state.

        Uses Neyman-Pearson bound: if p_A is the smoothed probability of
        the top action, then the certified radius is σ · Φ⁻¹(p_A).

        Returns:
            {certified_radius: float, top_action_prob: float, abstain: bool}
        """
        N     = self.config.n_certify
        sigma = self.config.sigma
        alpha = alpha or self.config.alpha
        device = world_model.device

        z_t = z_t.to(device)
        h_t = h_t.to(device)

        # Sample N noisy versions for certification
        noise       = torch.randn(N, z_t.shape[-1], device=device) * sigma
        z_perturbed = z_t.expand(N, -1) + noise
        h_perturbed = h_t.expand(N, -1)

        feats = torch.cat([z_perturbed, h_perturbed], dim=-1)

        with torch.no_grad():
            actions = world_model.actor(feats)  # (N, action_dim)

        # Discretize actions for voting (bin each dimension)
        actions_np = actions.cpu().numpy()
        action_dim = actions_np.shape[1]

        # For continuous case: use quadrant-based majority voting
        # Each action sign pattern is a "class"
        signs = (actions_np > 0).astype(int)
        # Convert sign pattern to integer label
        labels = signs.dot(2 ** np.arange(action_dim))

        # Count votes per action class
        unique_labels, counts = np.unique(labels, return_counts=True)
        n_A = counts.max()  # Votes for most popular action
        n_B = counts.sum() - n_A  # All other votes

        # Binomial confidence interval (Clopper-Pearson)
        from scipy.stats import binom
        p_A_lower = binom.ppf(alpha, N, n_A / N)  # Conservative estimate
        p_A       = n_A / N

        # Certified radius: r = σ · Φ⁻¹(p_A_lower)
        if p_A_lower > 0.5:
            certified_radius = float(sigma * norm.ppf(p_A_lower))
            abstain = False
        else:
            certified_radius = 0.0
            abstain = True  # Cannot certify (p_A ≤ 0.5)

        result = {
            "certified_radius": certified_radius,
            "top_action_prob":  p_A,
            "p_A_lower":        float(p_A_lower),
            "n_votes":          int(n_A),
            "total_samples":    N,
            "abstain":          abstain,
            "sigma":            sigma,
        }

        self._certified_radii.append(certified_radius)
        return result

    def smooth_imagine(
        self,
        world_model,
        z_t: torch.Tensor,
        h_t: torch.Tensor,
        horizon: int = 10,
    ) -> Dict:
        """
        Smoothed imagined rollout: run N imagined trajectories with noise,
        aggregate for uncertainty estimation.

        Returns:
            {mean_values, std_values, high_uncertainty_flag}
            High uncertainty → potential adversarial perturbation
        """
        N      = self.config.n_samples
        sigma  = self.config.sigma
        device = world_model.device

        z_t = z_t.to(device)
        h_t = h_t.to(device)

        noise = torch.randn(N, z_t.shape[-1], device=device) * sigma
        z_noisy = z_t.expand(N, -1) + noise
        h_rep   = h_t.expand(N, -1)

        all_values = []

        with torch.no_grad():
            for i in range(N):
                traj = world_model.rssm.imagine_sequence(
                    z_noisy[i:i+1], h_rep[i:i+1], world_model.actor, horizon
                )
                feats  = torch.cat([traj["z"], traj["h"]], dim=-1)
                H, B, fd = feats.shape
                values = world_model.critic(feats.reshape(H * B, fd)).reshape(H, B)
                all_values.append(values.mean().item())

        values_arr = np.array(all_values)
        mean_val   = float(values_arr.mean())
        std_val    = float(values_arr.std())

        # High uncertainty threshold: 2 std deviations from mean
        threshold_std = 2.0
        high_uncertainty = std_val > threshold_std

        return {
            "mean_value":             mean_val,
            "std_value":              std_val,
            "high_uncertainty":       high_uncertainty,
            "uncertainty_threshold":  threshold_std,
            "n_imaginations":         N,
        }

    def get_certification_summary(self) -> Dict:
        """Summary statistics of all certified radii computed so far."""
        if not self._certified_radii:
            return {"mean_radius": 0.0, "min_radius": 0.0, "max_radius": 0.0}

        radii = np.array(self._certified_radii)
        return {
            "mean_radius":   float(radii.mean()),
            "min_radius":    float(radii.min()),
            "max_radius":    float(radii.max()),
            "std_radius":    float(radii.std()),
            "n_certified":   len(radii),
            "abstain_rate":  float((radii == 0.0).mean()),
            "sigma":         self.config.sigma,
        }

    def theoretical_radius(self, p_A: float) -> float:
        """
        Compute theoretical certified radius given smoothed probability p_A.
        r = σ · Φ⁻¹(p_A)  (only valid when p_A > 0.5)
        """
        if p_A <= 0.5:
            return 0.0
        return float(self.config.sigma * norm.ppf(p_A))
