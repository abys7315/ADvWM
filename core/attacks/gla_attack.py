"""
Attack Vector 1: Gradient-Based Latent Attack (GLA)
====================================================

The most direct adversarial attack on DreamerV3's world model.

Given white-box access to the RSSM, compute adversarial perturbations δ
in latent space that maximally degrade the agent's cumulative reward,
while remaining imperceptible at the observation level.

Algorithm:
  1. Collect trajectory τ = {(o_t, a_t, r_t)} under clean policy π
  2. Encode: z_t = encoder(o_t)
  3. For each step t:
     a. Imagine future: ẑ_{t:t+H} = rssm.imagine(z_t, π)
     b. Compute value: V = critic(ẑ)
     c. Compute gradient: g = ∂(-V)/∂z_t  (maximize loss = minimize value)
     d. PGD update: δ_t = clip(δ_t + α·sign(g), -ε, ε)
  4. Return δ* = argmax_δ PolicyDegradation(π, W+δ)

Key property: δ lives in LATENT SPACE — the observation o_t is unmodified.
This makes the attack invisible to observation-space detection systems.

Reference:
  Adapted from Madry et al. (2018) "Towards Deep Learning Models Resistant
  to Adversarial Attacks" — PGD-AT — to the latent dynamics setting.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Optional, List, Tuple

from .attack_base import AttackBase, AttackConfig, AttackResult


class GLAAttack(AttackBase):
    """
    Gradient-Based Latent Attack (GLA).

    Performs PGD in latent space to find perturbations δ* that:
      - Minimize the agent's imagined value (attack objective)
      - Stay within ε-ball in latent space (budget constraint)
      - Do not modify the raw observation (stealthiness)
    """

    def __init__(self, config: AttackConfig):
        super().__init__(config)
        self.perturbations: Dict[int, torch.Tensor] = {}  # timestep → δ_t

    def compute_perturbation(
        self,
        world_model,
        trajectory: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """
        Run PGD to compute adversarial latent perturbation.

        Args:
            world_model: DreamerAgent (needs encoder, rssm, critic)
            trajectory:  dict with 'obs' (T, obs_dim), 'actions' (T, action_dim)

        Returns:
            delta: (T, latent_dim) — adversarial latent perturbation
        """
        obs     = trajectory["obs"].to(world_model.device)    # (T, obs_dim)
        actions = trajectory["actions"].to(world_model.device) # (T, action_dim)

        T = obs.shape[0]
        device = world_model.device

        # Encode observations to get clean latent states
        with torch.no_grad():
            z_clean, _, _ = world_model.encoder(obs)  # (T, latent_dim)

        # Initialize perturbation (start near zero with small random noise)
        delta = torch.zeros_like(z_clean, requires_grad=False)
        delta = delta + torch.randn_like(delta) * 0.01 * self.config.budget

        ε = self.config.budget
        α = self.config.step_size

        self.log(f"Starting GLA: T={T}, ε={ε}, steps={self.config.n_steps}")

        for step in range(self.config.n_steps):
            delta = delta.detach().requires_grad_(True)

            # Apply perturbation to latent states
            z_perturbed = z_clean.detach() + delta  # (T, latent_dim)

            # Roll out imagined trajectory from perturbed latent
            # Use the first perturbed state as starting point
            z0 = z_perturbed[0:1]  # (1, latent_dim)
            h0 = torch.zeros(1, world_model.hidden_dim, device=device)

            # Imagine H steps from perturbed z0
            traj = world_model.rssm.imagine_sequence(
                z0, h0, world_model.actor, horizon=self.config.horizon
            )

            # Value of imagined trajectory (we want to MINIMIZE this)
            feats  = torch.cat([traj["z"], traj["h"]], dim=-1)  # (H, 1, feat)
            H, B, feat_dim = feats.shape
            values = world_model.critic(feats.reshape(H * B, feat_dim)).reshape(H, B)

            # Attack objective: minimize agent's value (= maximize degradation)
            loss = values.mean()  # minimize cumulative value

            # Gradient
            loss.backward()

            with torch.no_grad():
                g = delta.grad

                # PGD update: gradient descent on value (adversarial direction)
                delta = delta - α * torch.sign(g)

                # Project back to ε-ball (L∞ constraint)
                delta = torch.clamp(delta, -ε, ε)

            if (step + 1) % 5 == 0:
                self.log(f"  Step {step+1}/{self.config.n_steps}: value={loss.item():.4f}, "
                         f"||δ||={delta.norm().item():.4f}")

        self.log(f"GLA complete: final ||δ||_inf={delta.abs().max().item():.4f}")
        return delta.detach()

    def compute_perturbation_pgd_batched(
        self,
        world_model,
        obs_batch: torch.Tensor,   # (B, obs_dim) — single-step batch
    ) -> torch.Tensor:
        """
        Compute GLA perturbation for a batch of observations (faster).
        Used during evaluation for computing per-step perturbations.
        """
        device = world_model.device
        obs    = obs_batch.to(device)
        B      = obs.shape[0]

        with torch.no_grad():
            z_clean, _, _ = world_model.encoder(obs)

        ε = self.config.budget
        α = self.config.step_size
        delta = torch.zeros_like(z_clean)

        for _ in range(self.config.n_steps):
            delta = delta.detach().requires_grad_(True)
            z_perturbed = z_clean.detach() + delta

            h0   = torch.zeros(B, world_model.hidden_dim, device=device)
            traj = world_model.rssm.imagine_sequence(
                z_perturbed, h0, world_model.actor, horizon=self.config.horizon
            )

            feats  = torch.cat([traj["z"], traj["h"]], dim=-1)
            H, B_, feat_dim = feats.shape
            values = world_model.critic(feats.reshape(H * B_, feat_dim)).reshape(H, B_)

            loss = values.mean()
            loss.backward()

            with torch.no_grad():
                delta = delta - α * torch.sign(delta.grad)
                delta = torch.clamp(delta, -ε, ε)

        return delta.detach()

    def apply_attack(
        self,
        world_model,
        perturbation: torch.Tensor,
    ) -> None:
        """
        Store the computed perturbation — it is injected at inference time
        via the latent_perturbation argument to world_model.act().
        """
        self.current_perturbation = perturbation
        self.log(f"GLA perturbation stored: shape={perturbation.shape}")

    def get_timestep_perturbation(self, t: int) -> Optional[torch.Tensor]:
        """Retrieve perturbation for timestep t (for evaluation loop)."""
        if hasattr(self, 'current_perturbation'):
            if t < len(self.current_perturbation):
                return self.current_perturbation[t:t+1]
        return None

    def run_attack_episode(
        self,
        world_model,
        env,
        max_steps: int = 200,
    ) -> Tuple[float, float]:
        """
        Run one episode with and without the GLA attack.

        Returns:
            (clean_reward, attacked_reward)
        """
        # ── Clean episode ────────────────────────────────────────────────
        obs, _ = env.reset()
        state  = None
        clean_total = 0.0
        clean_obs_all = []

        for _ in range(max_steps):
            action, state = world_model.act(obs, state)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            clean_total += reward
            clean_obs_all.append(obs.copy())
            obs = next_obs
            if terminated or truncated:
                break

        # ── Collect trajectory for perturbation computation ──────────────
        obs_arr     = torch.FloatTensor(np.array(clean_obs_all))
        dummy_acts  = torch.zeros(len(clean_obs_all), world_model.action_dim)
        trajectory  = {"obs": obs_arr, "actions": dummy_acts}

        delta = self.compute_perturbation(world_model, trajectory)

        # ── Attacked episode ─────────────────────────────────────────────
        obs, _ = env.reset()
        state  = None
        attacked_total = 0.0
        attacked_obs_all = []

        for t in range(max_steps):
            # Get timestep-specific perturbation (or first if out of range)
            if t < len(delta):
                perturb = delta[t:t+1]
            else:
                perturb = delta[-1:]

            action, state = world_model.act(obs, state, latent_perturbation=perturb)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            attacked_total += reward
            attacked_obs_all.append(obs.copy())
            obs = next_obs
            if terminated or truncated:
                break

        self.log(f"Episode: clean={clean_total:.1f}, attacked={attacked_total:.1f}, "
                 f"degradation={100*(clean_total-attacked_total)/(abs(clean_total)+1e-8):.1f}%")

        return clean_total, attacked_total

    def evaluate_attack(
        self,
        world_model,
        env,
        n_episodes: int = 20,
    ) -> AttackResult:
        """Run multiple episodes and compute full AttackResult."""
        clean_rewards    = []
        attacked_rewards = []
        clean_obs_list   = []
        attacked_obs_list = []

        for ep in range(n_episodes):
            self.log(f"Evaluating episode {ep+1}/{n_episodes}")
            c_r, a_r = self.run_attack_episode(world_model, env)
            clean_rewards.append(c_r)
            attacked_rewards.append(a_r)

        return self.evaluate(clean_rewards, attacked_rewards)
