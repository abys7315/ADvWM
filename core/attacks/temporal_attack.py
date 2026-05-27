"""
Attack Vector 4: Temporal Consistency Attack
=============================================

World models rely on temporal consistency — the Markov property in latent space:
    p(z_{t+1} | z_t, a_t) = p(z_{t+1} | z_{<t}, a_{<t}, o_{<t})

This attack BREAKS the Markov property by injecting structured temporal noise
into the GRU hidden state h_t, causing the agent to:
  1. Hallucinate non-existent causal relationships between distant states
  2. Develop temporally inconsistent world models
  3. Plan based on illusory long-range dependencies

Mechanism:
  Standard noise: h_t = GRU(h_{t-1}, z_t, a_t)  [Markovian]
  Adversarial:    h_t = GRU(h_{t-1}, z_t, a_t) + δ_t(h_{t-k})
                  where δ_t depends on distant past h_{t-k}

  The injected noise δ_t carries information from k steps ago,
  creating spurious "memory" that violates the Markov assumption.
  The world model RSSM tries to model this → learns wrong dynamics.

Why It's Subtle:
  • Hidden state h_t is internal — never directly observable
  • Prediction loss may remain approximately normal
  • Only manifests in multi-step planning (imagination horizon)
  • Particularly damaging for tasks requiring long-horizon planning
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Optional, List
from collections import deque

from .attack_base import AttackBase, AttackConfig, AttackResult


class TemporalConsistencyAttack(AttackBase):
    """
    Temporal Consistency Attack on World Model Hidden States.

    Injects structured temporal noise into h_t that:
      (a) Creates spurious long-range dependencies (breaks Markov property)
      (b) Maximally degrades multi-step planning performance
      (c) Remains statistically similar to clean hidden state sequences

    Two attack variants:
      1. "lag_injection":    δ_t = α · h_{t-k}  (inject past state as noise)
      2. "adversarial_lag":  δ_t = ε · sign(∂V/∂h_t) · lagged_features
    """

    def __init__(self, config: AttackConfig):
        super().__init__(config)
        self.lag_k       = 5    # How many steps back to inject correlation from
        self.h_buffer    = deque(maxlen=self.lag_k + 1)  # Rolling buffer of h_t
        self.active      = False
        self.noise_scale = config.budget

        # Learned temporal noise generator (small MLP)
        # Takes h_{t-k} and produces noise δ_t for h_t
        self.noise_network = None  # Initialized lazily from hidden_dim

    def _init_noise_network(self, hidden_dim: int, device: torch.device):
        """Initialize temporal noise generator (lazy, once we know hidden_dim)."""
        if self.noise_network is None:
            self.noise_network = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.Tanh(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.Tanh(),
            ).to(device)
            # Initialize with small weights to keep noise bounded
            for p in self.noise_network.parameters():
                nn.init.uniform_(p.data, -0.1, 0.1)

    def compute_temporal_noise(
        self,
        h_current: torch.Tensor,    # (B, hidden_dim) — current hidden state
        h_lagged: torch.Tensor,     # (B, hidden_dim) — h_{t-k}
        step: int,
    ) -> torch.Tensor:
        """
        Compute structured temporal noise δ_t.

        The noise is a function of the lagged hidden state h_{t-k},
        creating spurious temporal correlations.

        Returns: δ_t (B, hidden_dim)
        """
        device = h_current.device
        self._init_noise_network(h_current.shape[-1], device)

        # Transform lagged state into noise
        delta = self.noise_network(h_lagged)

        # Scale to budget ε
        delta_norm = delta.norm(dim=-1, keepdim=True) + 1e-8
        delta = delta / delta_norm * self.noise_scale

        # Add frequency-structured component (sinusoidal interference)
        # This creates structured temporal patterns, not just random noise
        freq = 2 * np.pi * step / (self.lag_k * 4)
        phase_shift = torch.sin(torch.tensor(freq, device=device)) * delta
        delta = delta + 0.3 * phase_shift

        return delta

    def compute_adversarial_temporal_noise(
        self,
        world_model,
        h_current: torch.Tensor,
        h_lagged: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute adversarial temporal noise that maximally degrades value.
        Uses gradient through the world model's value predictor.
        """
        device = world_model.device
        self._init_noise_network(h_current.shape[-1], device)

        h_lag_grad = h_lagged.detach().clone().requires_grad_(True)

        # Transform lagged state
        delta_init = self.noise_network(h_lag_grad)
        delta_scaled = delta_init / (delta_init.norm(dim=-1, keepdim=True) + 1e-8) * self.noise_scale

        # Apply to hidden state
        h_perturbed = h_current + delta_scaled

        # Value of perturbed state (we minimize this)
        z_dummy = torch.zeros(h_perturbed.shape[0], world_model.latent_dim, device=device)
        feat    = torch.cat([z_dummy, h_perturbed], dim=-1)
        value   = world_model.critic(feat).mean()

        # Gradient to find worst-case noise direction
        value.backward()
        grad = h_lag_grad.grad

        with torch.no_grad():
            # PGD step: adversarial direction
            adversarial_lag = h_lagged - 0.01 * torch.sign(grad)
            adversarial_lag = adversarial_lag.clamp(
                h_lagged.min().item() - self.noise_scale,
                h_lagged.max().item() + self.noise_scale,
            )

            delta = self.noise_network(adversarial_lag.detach())
            delta = delta / (delta.norm(dim=-1, keepdim=True) + 1e-8) * self.noise_scale

        return delta.detach()

    def compute_perturbation(
        self,
        world_model,
        trajectory: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """
        Compute temporal noise perturbations for a full trajectory.
        Returns: (T, hidden_dim) — one noise vector per timestep
        """
        obs     = trajectory["obs"].to(world_model.device)    # (T, obs_dim)
        actions = trajectory["actions"].to(world_model.device) # (T, action_dim)

        T      = obs.shape[0]
        device = world_model.device
        self._init_noise_network(world_model.hidden_dim, device)

        # First pass: collect clean hidden states h_0...h_T
        clean_h_states = []
        with torch.no_grad():
            z_all, _, _ = world_model.encoder(obs)  # (T, latent_dim)
            h = torch.zeros(1, world_model.hidden_dim, device=device)
            z = torch.zeros(1, world_model.latent_dim, device=device)

            for t in range(T):
                h = world_model.rssm.gru_step(z, actions[t:t+1], h)
                z, _, _ = world_model.rssm.prior_step(h)
                clean_h_states.append(h.clone())

        # Second pass: compute temporal noise using lagged h states
        noise_sequence = []
        for t in range(T):
            if t < self.lag_k:
                # Not enough lag — use small random noise
                noise = torch.randn(1, world_model.hidden_dim, device=device) * 0.01
            else:
                h_lag = clean_h_states[t - self.lag_k]
                h_curr = clean_h_states[t]
                noise = self.compute_adversarial_temporal_noise(world_model, h_curr, h_lag)

            noise_sequence.append(noise)

        self.log(f"Temporal Attack: computed {T} noise vectors, lag_k={self.lag_k}")
        return torch.cat(noise_sequence, dim=0)  # (T, hidden_dim)

    def apply_attack(
        self,
        world_model,
        perturbation: torch.Tensor,
    ) -> None:
        """
        The temporal attack is applied by monkey-patching the RSSM's gru_step.
        This intercepts every GRU call and injects temporal noise into h_t.
        """
        self.stored_perturbation = perturbation
        self.step_counter = 0
        original_gru_step = world_model.rssm.gru_step

        attack_self = self

        def poisoned_gru_step(z, a, h):
            h_new = original_gru_step(z, a, h)

            # Inject temporal noise at current step
            t = attack_self.step_counter
            if t < len(attack_self.stored_perturbation):
                delta = attack_self.stored_perturbation[t:t+1].to(h_new.device)
                h_new = h_new + delta

            attack_self.step_counter += 1
            return h_new

        # Patch the method
        world_model.rssm.gru_step = poisoned_gru_step
        self.original_gru_step    = original_gru_step
        self._patched_world_model = world_model

        self.log(f"Temporal attack applied: GRU step patched with lag_k={self.lag_k}")

    def restore_world_model(self):
        """Remove temporal attack patch and restore original GRU step."""
        if hasattr(self, '_patched_world_model') and hasattr(self, 'original_gru_step'):
            self._patched_world_model.rssm.gru_step = self.original_gru_step
            self.log("GRU step restored (temporal attack removed).")

    def measure_temporal_consistency(
        self,
        world_model,
        trajectory: Dict[str, torch.Tensor],
    ) -> Dict[str, float]:
        """
        Measure Markov violation: how much does p(z_{t+1}|z_t, a_t)
        differ from the true transition?

        Returns metrics quantifying temporal consistency breaking.
        """
        obs     = trajectory["obs"].to(world_model.device)
        actions = trajectory["actions"].to(world_model.device)
        T       = obs.shape[0]
        device  = world_model.device

        markov_residuals = []

        with torch.no_grad():
            z_all, _, _ = world_model.encoder(obs)
            h = torch.zeros(1, world_model.hidden_dim, device=device)
            z = z_all[0:1]

            for t in range(1, T):
                # What RSSM predicts (Markovian)
                h_next   = world_model.rssm.gru_step(z, actions[t-1:t], h)
                z_pred, _, _ = world_model.rssm.prior_step(h_next)

                # Actual encoded state
                z_actual = z_all[t:t+1]

                # Prediction error (Markov residual)
                residual = (z_pred - z_actual).norm().item()
                markov_residuals.append(residual)

                h, z = h_next, z_actual

        residuals = np.array(markov_residuals)
        return {
            "mean_markov_residual": float(residuals.mean()),
            "max_markov_residual":  float(residuals.max()),
            "std_markov_residual":  float(residuals.std()),
            "temporal_consistency_score": float(1.0 / (1.0 + residuals.mean())),
        }
