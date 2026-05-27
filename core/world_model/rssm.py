"""
Recurrent State Space Model (RSSM) — PyTorch-native DreamerV3-compatible implementation.

Architecture:
  Encoder:  o_t  → z_t  (CNN + MLP for image/vector obs)
  RSSM:    (h_t, z_t, a_t) → h_{t+1}, ẑ_{t+1}  (GRU-based latent dynamics)
  Decoder:  z_t, h_t → ô_t  (reconstructed observation)
  RewardPredictor: (z_t, h_t) → r_t

References:
  Hafner et al. (2023) "Mastering Diverse Domains with World Models" (DreamerV3)
  Hafner et al. (2020) "Dream to Control: Learning Behaviors by Latent Imagination" (DreamerV1)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal, Independent
from typing import Tuple, Dict, Optional


# ─────────────────────────────────────────────────────────────────────────────
# Utility: Symlog (DreamerV3's squashing function for rewards / values)
# ─────────────────────────────────────────────────────────────────────────────

def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log(torch.abs(x) + 1)


def symexp(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * (torch.exp(torch.abs(x)) - 1)


# ─────────────────────────────────────────────────────────────────────────────
# Encoder: Observation → Latent Stochastic State z_t
# ─────────────────────────────────────────────────────────────────────────────

class Encoder(nn.Module):
    """
    Encodes raw observations into a latent distribution z_t ~ q(z_t | o_t, h_t).

    Supports:
      - Vector observations (MLP encoder)
      - Image observations (CNN encoder, depth 48 channels)
    """

    def __init__(
        self,
        obs_dim: int,
        latent_dim: int = 32,
        hidden_dim: int = 256,
        is_image: bool = False,
        image_channels: int = 3,
        image_size: int = 64,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.latent_dim = latent_dim
        self.is_image = is_image

        if is_image:
            # Convolutional encoder for pixel observations
            self.cnn = nn.Sequential(
                nn.Conv2d(image_channels, 48, 4, 2),
                nn.SiLU(),
                nn.Conv2d(48, 96, 4, 2),
                nn.SiLU(),
                nn.Conv2d(96, 192, 4, 2),
                nn.SiLU(),
                nn.Conv2d(192, 384, 4, 2),
                nn.SiLU(),
                nn.Flatten(),
            )
            # Compute CNN output dim
            with torch.no_grad():
                dummy = torch.zeros(1, image_channels, image_size, image_size)
                cnn_out = self.cnn(dummy).shape[1]
            self.fc = nn.Linear(cnn_out, hidden_dim)
        else:
            # MLP encoder for vector observations
            self.fc = nn.Sequential(
                nn.Linear(obs_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
            )

        # Output mean + log-std for stochastic latent
        self.mean_layer = nn.Linear(hidden_dim, latent_dim)
        self.std_layer = nn.Linear(hidden_dim, latent_dim)

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            obs: (B, obs_dim) or (B, C, H, W)
        Returns:
            z:    (B, latent_dim)  — sampled latent
            mean: (B, latent_dim)  — distribution mean
            std:  (B, latent_dim)  — distribution std
        """
        if self.is_image:
            h = self.cnn(obs)
            h = F.silu(self.fc(h))
        else:
            h = self.fc(obs)

        mean = self.mean_layer(h)
        std = F.softplus(self.std_layer(h)) + 1e-5

        # Reparameterization trick
        dist = Independent(Normal(mean, std), 1)
        z = dist.rsample()
        return z, mean, std


# ─────────────────────────────────────────────────────────────────────────────
# RSSM: Recurrent State Space Model — Core Latent Dynamics
# ─────────────────────────────────────────────────────────────────────────────

class RSSM(nn.Module):
    """
    GRU-based Recurrent State Space Model.

    State:  (h_t, z_t)  where:
      h_t = deterministic recurrent state (GRU hidden state)
      z_t = stochastic latent state ~ Normal(μ, σ)

    Transitions:
      Prior (imagination): p(z_{t+1} | h_{t+1}) — no observation
      Posterior (encoding): q(z_{t+1} | h_{t+1}, o_{t+1}) — with observation

    This implements the core that adversarial attacks target.
    """

    def __init__(
        self,
        latent_dim: int = 32,
        hidden_dim: int = 512,
        action_dim: int = 6,
        embed_dim: int = 256,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim

        # GRU: deterministic transition
        self.gru = nn.GRUCell(
            input_size=latent_dim + action_dim,
            hidden_size=hidden_dim,
        )

        # Prior: p(z_{t+1} | h_{t+1}) — used during imagination
        self.prior_net = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.SiLU(),
        )
        self.prior_mean = nn.Linear(256, latent_dim)
        self.prior_std  = nn.Linear(256, latent_dim)

        # Posterior: q(z_{t+1} | h_{t+1}, embed(o_{t+1})) — used during training
        self.posterior_net = nn.Sequential(
            nn.Linear(hidden_dim + embed_dim, 256),
            nn.SiLU(),
        )
        self.posterior_mean = nn.Linear(256, latent_dim)
        self.posterior_std  = nn.Linear(256, latent_dim)

    def initial_state(self, batch_size: int, device: torch.device) -> Dict[str, torch.Tensor]:
        """Return zero-initialized RSSM state."""
        return {
            "h": torch.zeros(batch_size, self.hidden_dim, device=device),
            "z": torch.zeros(batch_size, self.latent_dim, device=device),
        }

    def gru_step(
        self, z: torch.Tensor, a: torch.Tensor, h: torch.Tensor
    ) -> torch.Tensor:
        """Single GRU step: (z_t, a_t, h_t) → h_{t+1}."""
        inp = torch.cat([z, a], dim=-1)
        return self.gru(inp, h)

    def prior_step(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Prior transition (imagination): p(z_{t+1} | h_{t+1}).
        Returns: z, mean, std
        """
        feat = self.prior_net(h)
        mean = self.prior_mean(feat)
        std  = F.softplus(self.prior_std(feat)) + 0.1

        dist = Independent(Normal(mean, std), 1)
        z    = dist.rsample()
        return z, mean, std

    def posterior_step(
        self, h: torch.Tensor, embed: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Posterior update: q(z_{t+1} | h_{t+1}, embed(o_{t+1})).
        Returns: z, mean, std
        """
        inp  = torch.cat([h, embed], dim=-1)
        feat = self.posterior_net(inp)
        mean = self.posterior_mean(feat)
        std  = F.softplus(self.posterior_std(feat)) + 0.1

        dist = Independent(Normal(mean, std), 1)
        z    = dist.rsample()
        return z, mean, std

    def observe_sequence(
        self,
        embeds: torch.Tensor,  # (T, B, embed_dim)
        actions: torch.Tensor, # (T, B, action_dim)
        state: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """
        Process a full sequence of observations to compute posteriors.
        Returns posteriors and priors for KL loss computation.

        This is the core function attacked by Gradient Latent Attack.
        """
        T, B, _ = embeds.shape
        device   = embeds.device

        if state is None:
            state = self.initial_state(B, device)

        h, z = state["h"], state["z"]

        posteriors = {"z": [], "mean": [], "std": [], "h": []}
        priors     = {"z": [], "mean": [], "std": []}

        for t in range(T):
            # GRU step
            h = self.gru_step(z, actions[t], h)

            # Prior (no observation)
            z_prior, prior_mean, prior_std = self.prior_step(h)

            # Posterior (with observation)
            z_post, post_mean, post_std = self.posterior_step(h, embeds[t])

            # Use posterior z during training
            z = z_post

            posteriors["z"].append(z_post)
            posteriors["mean"].append(post_mean)
            posteriors["std"].append(post_std)
            posteriors["h"].append(h)

            priors["z"].append(z_prior)
            priors["mean"].append(prior_mean)
            priors["std"].append(prior_std)

        # Stack along time dimension
        for key in posteriors:
            posteriors[key] = torch.stack(posteriors[key], dim=0)
        for key in priors:
            priors[key] = torch.stack(priors[key], dim=0)

        return posteriors, priors

    def imagine_sequence(
        self,
        z0: torch.Tensor,     # (B, latent_dim)
        h0: torch.Tensor,     # (B, hidden_dim)
        actor: nn.Module,
        horizon: int = 15,
    ) -> Dict[str, torch.Tensor]:
        """
        Roll out imagined trajectories purely in latent space (no real env).
        This is used by the actor-critic and also exploited by the GLA attack.

        Args:
            z0:     initial latent state
            h0:     initial hidden state
            actor:  policy network (z, h) → action
            horizon: imagination horizon

        Returns:
            Imagined trajectory: {z, h, a, mean, std}
        """
        z, h = z0, h0
        traj  = {"z": [], "h": [], "a": [], "mean": [], "std": []}

        for _ in range(horizon):
            # Policy action (straight-through for gradients)
            feat = torch.cat([z, h], dim=-1)
            a    = actor(feat)

            traj["z"].append(z)
            traj["h"].append(h)
            traj["a"].append(a)

            # GRU step
            h = self.gru_step(z, a, h)

            # Prior transition in imagination
            z, mean, std = self.prior_step(h)
            traj["mean"].append(mean)
            traj["std"].append(std)

        for key in traj:
            traj[key] = torch.stack(traj[key], dim=0)

        return traj

    def get_features(self, state: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Concatenate h and z into a single feature vector for policy/value."""
        return torch.cat([state["h"], state["z"]], dim=-1)


# ─────────────────────────────────────────────────────────────────────────────
# Decoder: Latent → Reconstructed Observation
# ─────────────────────────────────────────────────────────────────────────────

class Decoder(nn.Module):
    """
    Reconstructs observation from latent state (h_t, z_t).
    Used for world model training loss and stealthiness checking.
    """

    def __init__(
        self,
        latent_dim: int = 32,
        hidden_dim: int = 512,
        obs_dim: int = 24,
        is_image: bool = False,
        image_channels: int = 3,
        image_size: int = 64,
    ):
        super().__init__()
        self.is_image    = is_image
        self.image_size  = image_size
        feat_dim         = latent_dim + hidden_dim

        if is_image:
            self.fc = nn.Linear(feat_dim, 32 * 2 * 2)
            self.deconv = nn.Sequential(
                nn.ConvTranspose2d(32, 192, 5, 2),
                nn.SiLU(),
                nn.ConvTranspose2d(192, 96, 5, 2),
                nn.SiLU(),
                nn.ConvTranspose2d(96, 48, 6, 2),
                nn.SiLU(),
                nn.ConvTranspose2d(48, image_channels, 6, 2),
            )
        else:
            self.net = nn.Sequential(
                nn.Linear(feat_dim, 256),
                nn.SiLU(),
                nn.Linear(256, 256),
                nn.SiLU(),
                nn.Linear(256, obs_dim),
            )

    def forward(self, z: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        feat = torch.cat([z, h], dim=-1)
        if self.is_image:
            x = F.silu(self.fc(feat)).view(-1, 32, 2, 2)
            return self.deconv(x)
        return self.net(feat)


# ─────────────────────────────────────────────────────────────────────────────
# Reward Predictor
# ─────────────────────────────────────────────────────────────────────────────

class RewardPredictor(nn.Module):
    """
    Predicts scalar reward from latent state (h_t, z_t).
    Uses symlog(r) per DreamerV3.
    """

    def __init__(self, latent_dim: int = 32, hidden_dim: int = 512):
        super().__init__()
        feat_dim = latent_dim + hidden_dim
        self.net = nn.Sequential(
            nn.Linear(feat_dim, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, 1),
        )

    def forward(self, z: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        feat = torch.cat([z, h], dim=-1)
        return self.net(feat).squeeze(-1)


# ─────────────────────────────────────────────────────────────────────────────
# Termination Predictor
# ─────────────────────────────────────────────────────────────────────────────

class TerminationPredictor(nn.Module):
    """Predicts episode termination probability from latent state."""

    def __init__(self, latent_dim: int = 32, hidden_dim: int = 512):
        super().__init__()
        feat_dim = latent_dim + hidden_dim
        self.net = nn.Sequential(
            nn.Linear(feat_dim, 256),
            nn.SiLU(),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        feat = torch.cat([z, h], dim=-1)
        return self.net(feat).squeeze(-1)
