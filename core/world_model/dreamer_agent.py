"""
DreamerV3-compatible Agent: World Model + Actor-Critic trained via imagination.

Architecture:
  1. World Model (RSSM + Encoder + Decoder + RewardPredictor):
     Trained on real experience from replay buffer.
  2. Actor (policy):
     Trained purely on imagined rollouts from the world model.
  3. Critic (value function):
     Trained on imagined rollouts with lambda-returns.

Training Loop:
  Every N environment steps:
    - Update world model on sequences from replay buffer
    - Roll out imagined trajectories in latent space
    - Update actor + critic on imagined experience

This is the agent that adversarial attacks corrupt.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from typing import Dict, Optional, Tuple
import wandb
import os

from .rssm import RSSM, Encoder, Decoder, RewardPredictor, TerminationPredictor, symlog, symexp
from .replay_buffer import ReplayBuffer


# ─────────────────────────────────────────────────────────────────────────────
# Actor (Policy Network)
# ─────────────────────────────────────────────────────────────────────────────

class Actor(nn.Module):
    """
    Policy network trained on imagined experience.
    Outputs either continuous actions (Normal) or discrete (Categorical).
    """

    def __init__(
        self,
        feature_dim: int,   # latent_dim + hidden_dim
        action_dim: int,
        discrete: bool = False,
    ):
        super().__init__()
        self.discrete = discrete
        self.net = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, action_dim * (1 if discrete else 2)),
        )
        self.action_dim = action_dim

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        out = self.net(feat)
        if self.discrete:
            return torch.softmax(out, dim=-1)
        else:
            mean, log_std = out.chunk(2, dim=-1)
            std = F.softplus(log_std) + 1e-5
            noise = torch.randn_like(mean)
            action = torch.tanh(mean + std * noise)
            return action


# ─────────────────────────────────────────────────────────────────────────────
# Critic (Value Network)
# ─────────────────────────────────────────────────────────────────────────────

class Critic(nn.Module):
    """Lambda-returns value function trained on imagined trajectories."""

    def __init__(self, feature_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, 1),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.net(feat).squeeze(-1)


# ─────────────────────────────────────────────────────────────────────────────
# DreamerAgent
# ─────────────────────────────────────────────────────────────────────────────

class DreamerAgent(nn.Module):
    """
    Full DreamerV3-compatible agent.

    Supports:
      - Vector and image observations
      - Continuous and discrete action spaces
      - Adversarial perturbation injection (for attacks)
      - W&B logging
    """

    def __init__(
        self,
        obs_dim: int = 24,
        action_dim: int = 6,
        latent_dim: int = 32,
        hidden_dim: int = 512,
        embed_dim: int = 256,
        imagination_horizon: int = 15,
        gamma: float = 0.99,
        lambda_: float = 0.95,
        learning_rate: float = 3e-4,
        grad_clip: float = 100.0,
        is_image: bool = False,
        discrete_actions: bool = False,
        device: str = "cpu",
        use_wandb: bool = False,
    ):
        super().__init__()

        self.obs_dim     = obs_dim
        self.action_dim  = action_dim
        self.latent_dim  = latent_dim
        self.hidden_dim  = hidden_dim
        self.horizon     = imagination_horizon
        self.gamma       = gamma
        self.lambda_     = lambda_
        self.grad_clip   = grad_clip
        self.use_wandb   = use_wandb
        self.device      = torch.device(device)

        # ── World Model Components ──────────────────────────────────────────
        self.encoder    = Encoder(obs_dim, latent_dim, embed_dim, is_image)
        self.rssm       = RSSM(latent_dim, hidden_dim, action_dim, embed_dim)
        self.decoder    = Decoder(latent_dim, hidden_dim, obs_dim, is_image)
        self.reward_pred = RewardPredictor(latent_dim, hidden_dim)
        self.term_pred   = TerminationPredictor(latent_dim, hidden_dim)

        # ── Behavior (Actor-Critic) ─────────────────────────────────────────
        feature_dim = latent_dim + hidden_dim
        self.actor  = Actor(feature_dim, action_dim, discrete_actions)
        self.critic = Critic(feature_dim)

        # Move to device
        self.to(self.device)

        # ── Optimizers ─────────────────────────────────────────────────────
        wm_params = (
            list(self.encoder.parameters())
            + list(self.rssm.parameters())
            + list(self.decoder.parameters())
            + list(self.reward_pred.parameters())
            + list(self.term_pred.parameters())
        )
        self.wm_optimizer     = optim.AdamW(wm_params, lr=learning_rate, eps=1e-8)
        self.actor_optimizer  = optim.AdamW(self.actor.parameters(),  lr=3e-5, eps=1e-8)
        self.critic_optimizer = optim.AdamW(self.critic.parameters(), lr=3e-4, eps=1e-8)

        self._step = 0

    # ─────────────────────────────────────────────────────────────────────────
    # Policy interface (used during environment interaction)
    # ─────────────────────────────────────────────────────────────────────────

    @torch.no_grad()
    def act(
        self,
        obs: np.ndarray,
        state: Optional[Dict[str, torch.Tensor]] = None,
        latent_perturbation: Optional[torch.Tensor] = None,
    ) -> Tuple[np.ndarray, Dict[str, torch.Tensor]]:
        """
        Select action from observation.

        Args:
            obs:                 raw observation (obs_dim,)
            state:               current RSSM state {h, z}
            latent_perturbation: adversarial δ to add to z (Attack Vector 1)

        Returns:
            action: (action_dim,) numpy array
            state:  updated RSSM state
        """
        obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)

        if state is None:
            state = self.rssm.initial_state(1, self.device)

        # Encode observation
        z, _, _ = self.encoder(obs_t)

        # Inject adversarial perturbation if provided
        if latent_perturbation is not None:
            z = z + latent_perturbation.to(self.device)

        # GRU step: need previous action — use zeros for first step
        dummy_action = torch.zeros(1, self.action_dim, device=self.device)
        h = self.rssm.gru_step(state["z"], dummy_action, state["h"])

        # Posterior update
        embed = self.encoder.mean_layer(F.silu(self.encoder.fc(obs_t)))  # quick embed
        z_post, _, _ = self.rssm.posterior_step(h, embed)

        # Select action
        feat   = torch.cat([z_post, h], dim=-1)
        action = self.actor(feat)

        new_state = {"h": h, "z": z_post}
        return action.squeeze(0).cpu().numpy(), new_state

    # ─────────────────────────────────────────────────────────────────────────
    # World Model Training
    # ─────────────────────────────────────────────────────────────────────────

    def update_world_model(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """
        Train world model on a batch of sequences from the replay buffer.

        Loss = Reconstruction Loss + KL Loss + Reward Loss + Termination Loss

        Returns dict of loss components for logging.
        """
        obs      = batch["obs"]      # (T, B, obs_dim)
        actions  = batch["actions"]  # (T, B, action_dim)
        rewards  = batch["rewards"]  # (T, B)
        next_obs = batch["next_obs"] # (T, B, obs_dim)
        dones    = batch["dones"]    # (T, B)

        T, B, _ = obs.shape

        # Encode all observations
        obs_flat    = obs.reshape(T * B, -1)
        z_all, mean_all, std_all = self.encoder(obs_flat)

        embeds = z_all.reshape(T, B, -1)

        # Forward through RSSM
        posteriors, priors = self.rssm.observe_sequence(embeds, actions)

        # Decode
        h_flat = posteriors["h"].reshape(T * B, -1)
        z_flat = posteriors["z"].reshape(T * B, -1)
        obs_recon = self.decoder(z_flat, h_flat)

        # Reward prediction
        reward_pred = self.reward_pred(z_flat, h_flat)

        # Termination prediction
        term_pred = self.term_pred(z_flat, h_flat)

        # ── Losses ────────────────────────────────────────────────────────
        # 1. Reconstruction loss (log-likelihood under N(recon, 1))
        obs_flat_target = obs.reshape(T * B, -1)
        recon_loss = F.mse_loss(obs_recon, obs_flat_target)

        # 2. KL divergence: posterior q vs prior p
        post_mean = posteriors["mean"].reshape(T * B, -1)
        post_std  = posteriors["std"].reshape(T * B, -1)
        prior_mean = priors["mean"].reshape(T * B, -1)
        prior_std  = priors["std"].reshape(T * B, -1)

        kl = torch.distributions.kl_divergence(
            torch.distributions.Normal(post_mean, post_std),
            torch.distributions.Normal(prior_mean, prior_std),
        ).sum(-1).mean()
        kl = torch.clamp(kl, min=1.0)  # KL balancing (free bits)

        # 3. Reward loss (symlog)
        reward_target = symlog(rewards.reshape(T * B))
        reward_loss   = F.mse_loss(reward_pred, reward_target)

        # 4. Termination loss (BCE)
        term_target = dones.float().reshape(T * B)
        term_loss   = F.binary_cross_entropy(term_pred, term_target)

        total_loss = recon_loss + 0.1 * kl + reward_loss + 0.1 * term_loss

        # Optimize
        self.wm_optimizer.zero_grad()
        total_loss.backward()
        nn.utils.clip_grad_norm_(self.parameters(), self.grad_clip)
        self.wm_optimizer.step()

        return {
            "wm/recon_loss":  recon_loss.item(),
            "wm/kl_loss":     kl.item(),
            "wm/reward_loss": reward_loss.item(),
            "wm/term_loss":   term_loss.item(),
            "wm/total_loss":  total_loss.item(),
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Actor-Critic Training (via Imagination)
    # ─────────────────────────────────────────────────────────────────────────

    def update_actor_critic(
        self,
        start_z: torch.Tensor,
        start_h: torch.Tensor,
    ) -> Dict[str, float]:
        """
        Train actor and critic purely on imagined rollouts.

        1. Imagine H-step trajectories from start states
        2. Compute lambda-returns
        3. Actor maximizes value, Critic minimizes TD error
        """
        traj = self.rssm.imagine_sequence(start_z, start_h, self.actor, self.horizon)

        # Features at each imagined step
        feats   = torch.cat([traj["z"], traj["h"]], dim=-1)  # (H, B, feat)
        H, B, _ = feats.shape

        # Value estimates
        values = self.critic(feats.reshape(H * B, -1)).reshape(H, B)

        # Imagined rewards from world model
        z_flat  = traj["z"].reshape(H * B, -1)
        h_flat  = traj["h"].reshape(H * B, -1)
        rewards = symexp(self.reward_pred(z_flat, h_flat)).reshape(H, B)
        terms   = self.term_pred(z_flat, h_flat).reshape(H, B)

        # Lambda returns (TD(λ))
        returns = self._lambda_returns(rewards, values, terms)

        # Critic loss
        critic_loss = F.mse_loss(values[:-1], returns[:-1].detach())
        self.critic_optimizer.zero_grad()
        critic_loss.backward(retain_graph=True)
        nn.utils.clip_grad_norm_(self.critic.parameters(), self.grad_clip)
        self.critic_optimizer.step()

        # Actor loss: maximize value (policy gradient via straight-through)
        actor_feats = feats[:-1].detach().requires_grad_(True)
        actor_vals  = self.critic(actor_feats.reshape((H-1) * B, -1)).reshape(H-1, B)
        actor_loss  = -actor_vals.mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), self.grad_clip)
        self.actor_optimizer.step()

        return {
            "behavior/actor_loss":  actor_loss.item(),
            "behavior/critic_loss": critic_loss.item(),
            "behavior/mean_return": returns.mean().item(),
        }

    def _lambda_returns(
        self,
        rewards: torch.Tensor,  # (H, B)
        values: torch.Tensor,   # (H, B)
        terms: torch.Tensor,    # (H, B) — termination probs
    ) -> torch.Tensor:
        """Compute lambda-returns (TD(λ)) for actor-critic training."""
        H, B = rewards.shape
        returns = torch.zeros_like(rewards)
        last    = values[-1]

        for t in reversed(range(H - 1)):
            bootstrap = (1 - terms[t]) * ((1 - self.lambda_) * values[t + 1] + self.lambda_ * last)
            returns[t] = rewards[t] + self.gamma * bootstrap
            last = returns[t]

        return returns

    # ─────────────────────────────────────────────────────────────────────────
    # Training Step
    # ─────────────────────────────────────────────────────────────────────────

    def train_step(self, buffer: ReplayBuffer, batch_size: int = 16) -> Dict[str, float]:
        """Single training step: update world model + actor-critic."""
        if len(buffer) < batch_size * buffer.sequence_length:
            return {}

        batch  = buffer.sample_sequences(batch_size)
        losses = {}

        # World model update
        wm_losses = self.update_world_model(batch)
        losses.update(wm_losses)

        # Get start states for imagination from world model
        with torch.no_grad():
            T, B, _ = batch["obs"].shape
            obs_flat = batch["obs"].reshape(T * B, -1)
            z, _, _  = self.encoder(obs_flat)

            # Take random timesteps as imagination starting points
            idx     = torch.randint(0, T * B, (batch_size,))
            start_z = z[idx]
            start_h = torch.zeros(batch_size, self.hidden_dim, device=self.device)

        # Actor-critic update
        ac_losses = self.update_actor_critic(start_z, start_h)
        losses.update(ac_losses)

        self._step += 1

        if self.use_wandb and self._step % 100 == 0:
            wandb.log(losses, step=self._step)

        return losses

    def save(self, path: str):
        """Save agent state dict."""
        torch.save({
            "encoder":      self.encoder.state_dict(),
            "rssm":         self.rssm.state_dict(),
            "decoder":      self.decoder.state_dict(),
            "reward_pred":  self.reward_pred.state_dict(),
            "term_pred":    self.term_pred.state_dict(),
            "actor":        self.actor.state_dict(),
            "critic":       self.critic.state_dict(),
            "step":         self._step,
        }, path)
        print(f"[DreamerAgent] Saved to {path}")

    def load(self, path: str):
        """Load agent state dict."""
        ckpt = torch.load(path, map_location=self.device)
        self.encoder.load_state_dict(ckpt["encoder"])
        self.rssm.load_state_dict(ckpt["rssm"])
        self.decoder.load_state_dict(ckpt["decoder"])
        self.reward_pred.load_state_dict(ckpt["reward_pred"])
        self.term_pred.load_state_dict(ckpt["term_pred"])
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self._step = ckpt.get("step", 0)
        print(f"[DreamerAgent] Loaded from {path} (step={self._step})")
