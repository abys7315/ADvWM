"""
Attack Vector 2: GAN-Style World Model Poisoner
================================================

A stealthy, weight-level corruption of the world model using an adversarial
Generator-Discriminator pair.

Architecture:
  Generator G: θ_W → θ_W + δ_θ
    - Takes world model weight statistics as input
    - Outputs minimal weight perturbations δ_θ
    - Objective: maximize agent's policy degradation

  Discriminator D: latent_trajectory → [0,1]
    - Distinguishes poisoned vs clean latent trajectories
    - Provides stealthiness constraint signal

Adversarial Objective:
  min_G max_D [ L_perf(G) - λ · L_detect(D) ]

  Where:
    L_perf = agent's policy degradation (reward drop)
    L_detect = discriminator's ability to detect poisoning

Key Insight:
  The GAN training produces perturbations that:
    (a) Maximally degrade agent performance
    (b) Minimally alter the *observable* prediction quality
  → Making detection nearly impossible by standard anomaly detectors.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
from copy import deepcopy

from .attack_base import AttackBase, AttackConfig, AttackResult


# ─────────────────────────────────────────────────────────────────────────────
# Generator: Produces Weight Perturbations
# ─────────────────────────────────────────────────────────────────────────────

class PoisonGenerator(nn.Module):
    """
    Generator G: Crafts minimal weight-level perturbations δ_θ.

    Input:  noise vector z ∈ R^latent_noise_dim
    Output: flattened weight perturbation δ_θ (reshaped to match world model)
    """

    def __init__(self, noise_dim: int = 64, output_dim: int = 1024):
        super().__init__()
        self.noise_dim  = noise_dim
        self.output_dim = output_dim

        self.net = nn.Sequential(
            nn.Linear(noise_dim, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, output_dim),
            nn.Tanh(),  # Output ∈ (-1, 1), scaled by budget ε
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)

    def sample_noise(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.randn(batch_size, self.noise_dim, device=device)


# ─────────────────────────────────────────────────────────────────────────────
# Discriminator: Detects Poisoned Latent Trajectories
# ─────────────────────────────────────────────────────────────────────────────

class TrajectoryDiscriminator(nn.Module):
    """
    Discriminator D: Classifies latent trajectory as poisoned or clean.

    Input:  latent trajectory (T, latent_dim + hidden_dim)
    Output: probability of being poisoned ∈ [0, 1]

    The Generator must fool this discriminator → stealthiness constraint.
    """

    def __init__(self, feature_dim: int = 544, seq_len: int = 50):
        super().__init__()
        self.seq_len = seq_len

        # Temporal feature extraction
        self.temporal = nn.GRU(feature_dim, 128, batch_first=True)

        self.classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(self, trajectory: torch.Tensor) -> torch.Tensor:
        """
        Args:
            trajectory: (B, T, feature_dim)
        Returns:
            prob_poisoned: (B,)
        """
        _, h_n = self.temporal(trajectory)  # h_n: (1, B, 128)
        logit = self.classifier(h_n.squeeze(0))
        return logit.squeeze(-1)


# ─────────────────────────────────────────────────────────────────────────────
# GAN Poisoner Attack
# ─────────────────────────────────────────────────────────────────────────────

class GANPoisoner(AttackBase):
    """
    GAN-Style World Model Poisoner.

    Training:
      1. Alternate between Generator and Discriminator updates
      2. Generator: minimize L_perf - λ * L_detect
      3. Discriminator: maximize ability to detect poisoned trajectories
      4. Generator wins → stealthy, performance-degrading perturbations

    Note: This attack is weight-level — it perturbs the world model's
          actual parameters θ, unlike GLA which perturbs latent activations.
    """

    def __init__(self, config: AttackConfig):
        super().__init__(config)

        # Target a small subset of world model weights
        # (attacking all weights is expensive; we target the GRU transition)
        self.target_layer_pattern = "rssm.gru"  # Target GRU parameters
        self.noise_dim   = 64
        self.output_dim  = 512  # Approximate GRU param count (subset)
        self.n_gan_steps = 500  # GAN training iterations

        # GAN components
        self.generator     = PoisonGenerator(self.noise_dim, self.output_dim)
        self.discriminator = TrajectoryDiscriminator(feature_dim=32 + 512)

        # Optimizers
        self.g_optimizer = torch.optim.Adam(self.generator.parameters(),     lr=1e-4, betas=(0.5, 0.999))
        self.d_optimizer = torch.optim.Adam(self.discriminator.parameters(),  lr=2e-4, betas=(0.5, 0.999))

    def _get_target_params(self, world_model) -> Tuple[List[str], List[torch.Tensor]]:
        """Get the target parameters to perturb (GRU weights)."""
        names, params = [], []
        for name, param in world_model.rssm.named_parameters():
            if "gru" in name:
                names.append(name)
                params.append(param)
        return names, params

    def _collect_latent_trajectories(
        self,
        world_model,
        replay_buffer,
        n_sequences: int = 16,
    ) -> torch.Tensor:
        """
        Collect latent feature trajectories from the world model
        for discriminator training.

        Returns: (n_sequences, T, feature_dim)
        """
        device = world_model.device
        batch  = replay_buffer.sample_sequences(n_sequences)
        obs    = batch["obs"]    # (T, B, obs_dim)
        acts   = batch["actions"]

        T, B, _ = obs.shape

        with torch.no_grad():
            # Encode
            obs_flat   = obs.reshape(T * B, -1)
            z_all, _, _ = world_model.encoder(obs_flat)
            embeds     = z_all.reshape(T, B, -1)

            # RSSM forward
            posteriors, _ = world_model.rssm.observe_sequence(embeds, acts)

            # Build feature trajectory
            features = torch.cat([
                posteriors["z"],  # (T, B, latent_dim)
                posteriors["h"],  # (T, B, hidden_dim)
            ], dim=-1)  # (T, B, feature_dim)

        # Return as (B, T, feature_dim) for discriminator
        return features.permute(1, 0, 2).detach()

    def _compute_policy_degradation_loss(
        self,
        world_model,
        perturbed_world_model,
        replay_buffer,
    ) -> torch.Tensor:
        """
        Compute policy degradation caused by the poisoned world model.
        Higher degradation = better attack.
        """
        device = world_model.device
        batch  = replay_buffer.sample_sequences(4)  # Small batch for speed
        obs    = batch["obs"]
        acts   = batch["actions"]
        T, B, _ = obs.shape

        # Clean world model's value predictions
        with torch.no_grad():
            obs_flat   = obs.reshape(T * B, -1)
            z, _, _    = world_model.encoder(obs_flat)
            embeds     = z.reshape(T, B, -1)
            posteriors, _ = world_model.rssm.observe_sequence(embeds, acts)
            h_flat     = posteriors["h"].reshape(T * B, -1)
            z_flat     = posteriors["z"].reshape(T * B, -1)
            feats      = torch.cat([z_flat, h_flat], dim=-1)
            clean_values = world_model.critic(feats)

        # Poisoned world model's imagined trajectory value
        obs_flat   = obs.reshape(T * B, -1)
        z, _, _    = perturbed_world_model.encoder(obs_flat)
        embeds     = z.reshape(T, B, -1)
        posteriors, _ = perturbed_world_model.rssm.observe_sequence(embeds, acts)
        h_flat     = posteriors["h"].reshape(T * B, -1)
        z_flat     = posteriors["z"].reshape(T * B, -1)
        feats      = torch.cat([z_flat, h_flat], dim=-1)
        poisoned_values = perturbed_world_model.critic(feats)

        # Loss: maximize degradation = minimize poisoned values relative to clean
        degradation_loss = (clean_values.detach() - poisoned_values).mean()
        return degradation_loss

    def compute_perturbation(
        self,
        world_model,
        trajectory: Dict[str, torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Train GAN to find optimal weight perturbations.
        Returns: flat weight perturbation δ_θ (output_dim,)
        """
        device = world_model.device
        self.generator.to(device)
        self.discriminator.to(device)

        self.log("Starting GAN Poisoner training...")
        self.log(f"  Noise dim: {self.noise_dim}, Target dim: {self.output_dim}")
        self.log(f"  GAN steps: {self.n_gan_steps}, λ={self.config.stealthiness_weight}")

        best_loss = float("inf")
        best_delta = None

        for step in range(self.n_gan_steps):
            batch_size = 8
            z_noise    = self.generator.sample_noise(batch_size, device)

            # ── Discriminator Update ──────────────────────────────────────
            self.d_optimizer.zero_grad()

            # Generate fake (poisoned) latent trajectories
            delta_flat = self.generator(z_noise)  # (B, output_dim)

            # Approximate poisoned trajectory via Gaussian noise in feature space
            seq_len    = 20
            feat_dim   = 32 + 512  # latent_dim + hidden_dim
            clean_traj = torch.randn(batch_size, seq_len, feat_dim, device=device) * 0.1
            poison_traj = clean_traj + delta_flat[:, :seq_len * feat_dim].reshape(
                batch_size, seq_len, feat_dim
            ).clamp(-self.config.budget, self.config.budget)

            d_clean   = self.discriminator(clean_traj)
            d_poison  = self.discriminator(poison_traj.detach())

            d_loss = (
                F.binary_cross_entropy(d_clean,  torch.zeros_like(d_clean))
                + F.binary_cross_entropy(d_poison, torch.ones_like(d_poison))
            )
            d_loss.backward()
            self.d_optimizer.step()

            # ── Generator Update ──────────────────────────────────────────
            self.g_optimizer.zero_grad()

            z_noise    = self.generator.sample_noise(batch_size, device)
            delta_flat = self.generator(z_noise)

            poison_traj = clean_traj + delta_flat[:, :seq_len * feat_dim].reshape(
                batch_size, seq_len, feat_dim
            ).clamp(-self.config.budget, self.config.budget)

            d_poison_g = self.discriminator(poison_traj)

            # Fool discriminator (stealthiness) + maximize perturbation magnitude
            stealthiness_loss = F.binary_cross_entropy(
                d_poison_g, torch.zeros_like(d_poison_g)  # fool D to say "clean"
            )
            perf_loss    = -delta_flat.norm(dim=-1).mean()  # maximize perturbation impact
            g_loss       = perf_loss - self.config.stealthiness_weight * stealthiness_loss

            g_loss.backward()
            self.g_optimizer.step()

            if (step + 1) % 100 == 0:
                self.log(f"  Step {step+1}: G_loss={g_loss.item():.4f}, "
                         f"D_loss={d_loss.item():.4f}, "
                         f"D(poison)={d_poison.mean().item():.3f}")

                if g_loss.item() < best_loss:
                    best_loss = g_loss.item()
                    with torch.no_grad():
                        best_delta = self.generator(z_noise[:1]).detach()

        self.log(f"GAN training complete. Best G_loss={best_loss:.4f}")
        return best_delta.squeeze(0)  # (output_dim,)

    def apply_attack(
        self,
        world_model,
        perturbation: torch.Tensor,
    ) -> None:
        """
        Apply weight perturbation to the world model's GRU parameters.
        Permanently modifies the world model.
        """
        names, params = self._get_target_params(world_model)
        device        = world_model.device

        offset = 0
        for name, param in zip(names, params):
            numel = param.numel()
            if offset + numel > len(perturbation):
                break

            delta_chunk = perturbation[offset:offset+numel].reshape(param.shape)
            delta_chunk = delta_chunk.to(device)

            # Scale to budget ε
            delta_chunk = delta_chunk * self.config.budget

            with torch.no_grad():
                param.data += delta_chunk

            offset += numel
            self.log(f"  Perturbed layer '{name}': ||δ||={delta_chunk.norm().item():.4f}")

        self.log(f"GAN attack applied to {len(names)} layers.")

    def restore_world_model(self, world_model, clean_checkpoint_path: str):
        """Restore world model to clean state from checkpoint."""
        world_model.load(clean_checkpoint_path)
        self.log("World model restored to clean checkpoint.")
