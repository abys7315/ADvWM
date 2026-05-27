"""
Attack Vector 3: Replay Buffer Poisoning
=========================================

The most stealthy and insidious attack vector.

Threat Model:
  An attacker with access to the agent's replay buffer injects
  carefully crafted (o_t, a_t, o_{t+1}, r_t) transitions that look
  like valid environment experience, but contain perturbed dynamics.

  Over many training iterations, the world model silently learns
  WRONG transition dynamics — the agent's memory of reality is
  slowly poisoned.

Attack Strategy:
  1. Craft adversarial transitions: o_{t+1}* ≠ f_env(o_t, a_t)
     The next_obs is perturbed to misrepresent the true dynamics.
  2. Inject with rate ρ into the replay buffer
  3. The world model trains on a mix of clean + poisoned data
  4. Over time, poisoned dynamics dominate → policy degrades

Why It's Devastating:
  • Gradual and cumulative — no single suspicious event
  • No gradient access required — only buffer access
  • World model reports normal training loss (MSE ≈ normal)
  • Attack is almost indistinguishable from noisy observations

Design:
  Adversarial next_obs = o_t + δ where:
    δ = ε · sign( ∂L_world_model / ∂next_obs )
  (Pushes next_obs to maximize world model prediction error)
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

from .attack_base import AttackBase, AttackConfig, AttackResult


class ReplayPoisonAttack(AttackBase):
    """
    Replay Buffer Poisoning Attack.

    Crafts adversarial transitions and injects them into the replay buffer
    at a configurable rate. The world model gradually learns wrong dynamics.

    Supports two injection strategies:
      1. random_episode: Replace random episodes with poisoned versions
      2. targeted_action: Craft poisoned transitions for specific action types
    """

    def __init__(self, config: AttackConfig):
        super().__init__(config)
        self.injection_rate  = config.injection_rate  # ρ: fraction of buffer to poison
        self.n_injected      = 0
        self.injection_log   = []

    def craft_adversarial_transition(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        next_obs: np.ndarray,
        reward: float,
        world_model,
        attack_mode: str = "dynamics_shift",
    ) -> Tuple[np.ndarray, float]:
        """
        Craft a poisoned (next_obs, reward) pair.

        Modes:
          "dynamics_shift":  Perturb next_obs to misrepresent transition dynamics
          "reward_shift":    Manipulate reward signal to corrupt value learning
          "combined":        Both dynamics and reward manipulation

        Returns:
            (adversarial_next_obs, adversarial_reward)
        """
        device = world_model.device
        obs_t  = torch.FloatTensor(obs).unsqueeze(0).to(device)
        next_t = torch.FloatTensor(next_obs).unsqueeze(0).to(device).requires_grad_(True)
        act_t  = torch.FloatTensor(action).unsqueeze(0).to(device)

        if attack_mode in ("dynamics_shift", "combined"):
            # Compute world model's predicted next_obs
            with torch.no_grad():
                z_curr, _, _ = world_model.encoder(obs_t)
                h_curr       = torch.zeros(1, world_model.hidden_dim, device=device)

            # Forward pass with gradient through next_obs
            z_next_actual, _, _ = world_model.encoder(next_t)

            # World model's prior prediction for next_obs
            h_next  = world_model.rssm.gru_step(z_curr.detach(), act_t, h_curr)
            z_prior, prior_mean, prior_std = world_model.rssm.prior_step(h_next)

            # Loss: maximize KL between actual posterior and prior
            # This makes the world model's transition predictions wrong
            posterior_dist = torch.distributions.Normal(z_next_actual, torch.ones_like(z_next_actual))
            prior_dist     = torch.distributions.Normal(prior_mean.detach(), prior_std.detach())

            kl_loss = torch.distributions.kl_divergence(posterior_dist, prior_dist).sum()
            kl_loss.backward()

            with torch.no_grad():
                # FGSM: perturb next_obs to maximize world model error
                delta      = self.config.budget * torch.sign(next_t.grad)
                adv_next   = next_t + delta
                adv_next   = adv_next.clamp(
                    next_t.min().item(),
                    next_t.max().item()
                )
            adv_next_np = adv_next.squeeze(0).cpu().numpy()
        else:
            adv_next_np = next_obs.copy()

        # Reward poisoning
        if attack_mode in ("reward_shift", "combined"):
            # Flip reward sign or shift to confuse value learning
            adv_reward = -reward + np.random.normal(0, 0.1)
        else:
            adv_reward = reward

        return adv_next_np, adv_reward

    def compute_perturbation(
        self,
        world_model,
        trajectory: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """
        For replay poisoning, the 'perturbation' is the set of poisoned transitions.
        Returns: poisoned_next_obs (T, obs_dim)
        """
        obs      = trajectory["obs"]     # (T, obs_dim)
        actions  = trajectory["actions"] # (T, action_dim)
        next_obs = trajectory.get("next_obs", obs)  # (T, obs_dim)
        rewards  = trajectory.get("rewards", torch.zeros(len(obs)))

        T = obs.shape[0]
        poisoned_next_obs = np.zeros_like(next_obs.numpy())

        self.log(f"Crafting adversarial transitions for {T} steps (budget={self.config.budget})")

        for t in range(T):
            adv_next, _ = self.craft_adversarial_transition(
                obs=obs[t].numpy(),
                action=actions[t].numpy(),
                next_obs=next_obs[t].numpy(),
                reward=rewards[t].item(),
                world_model=world_model,
                attack_mode="dynamics_shift",
            )
            poisoned_next_obs[t] = adv_next

        return torch.FloatTensor(poisoned_next_obs)

    def apply_attack(
        self,
        world_model,
        perturbation: torch.Tensor,
    ) -> None:
        """Replay poisoning is applied via inject_into_buffer(), not here."""
        self.log("Replay poisoning: use inject_into_buffer() to apply.")

    def inject_into_buffer(
        self,
        replay_buffer,
        world_model,
        env,
        n_poison_episodes: int = 10,
    ) -> int:
        """
        Collect episodes and inject poisoned versions into the replay buffer.

        Args:
            replay_buffer:     target ReplayBuffer
            world_model:       DreamerAgent (for crafting perturbations)
            env:               environment for collecting episodes
            n_poison_episodes: number of poisoned episodes to inject

        Returns:
            total transitions injected
        """
        total_injected = 0

        for ep in range(n_poison_episodes):
            obs, _ = env.reset()
            state  = None
            episode = {"obs": [], "actions": [], "next_obs": [], "rewards": [], "dones": []}

            # Collect clean episode
            for _ in range(200):
                action, state = world_model.act(obs, state)
                next_obs, reward, terminated, truncated, _ = env.step(action)

                episode["obs"].append(obs.copy())
                episode["actions"].append(action.copy())
                episode["next_obs"].append(next_obs.copy())
                episode["rewards"].append(reward)
                episode["dones"].append(terminated or truncated)

                obs = next_obs
                if terminated or truncated:
                    break

            T = len(episode["rewards"])

            # Craft poisoned transitions
            obs_t      = torch.FloatTensor(np.array(episode["obs"]))
            acts_t     = torch.FloatTensor(np.array(episode["actions"]))
            next_obs_t = torch.FloatTensor(np.array(episode["next_obs"]))
            rewards_t  = torch.FloatTensor(episode["rewards"])

            traj = {"obs": obs_t, "actions": acts_t, "next_obs": next_obs_t, "rewards": rewards_t}

            # Only poison a fraction of transitions (injection_rate)
            n_to_poison = max(1, int(T * self.injection_rate))
            poison_idx  = np.random.choice(T, n_to_poison, replace=False)

            poisoned_next_obs = np.array(episode["next_obs"]).copy()

            for t in poison_idx:
                adv_next, _ = self.craft_adversarial_transition(
                    obs=episode["obs"][t],
                    action=episode["actions"][t],
                    next_obs=episode["next_obs"][t],
                    reward=episode["rewards"][t],
                    world_model=world_model,
                )
                poisoned_next_obs[t] = adv_next

            # Inject into replay buffer
            n_injected = replay_buffer.inject_poisoned_transitions(
                poisoned_obs      = np.array(episode["obs"]),
                poisoned_actions  = np.array(episode["actions"]),
                poisoned_rewards  = np.array(episode["rewards"]),
                poisoned_next_obs = poisoned_next_obs,
            )

            total_injected   += n_injected
            self.n_injected  += n_injected
            self.injection_log.append({
                "episode":       ep,
                "n_transitions": T,
                "n_poisoned":    n_to_poison,
                "poison_rate":   n_to_poison / T,
            })

            self.log(f"Episode {ep+1}: injected {n_to_poison}/{T} poisoned transitions "
                     f"(rate={n_to_poison/T:.1%})")

        stats = replay_buffer.get_poisoning_stats()
        self.log(f"Buffer poisoning: {stats['poison_rate']:.1%} poisoned "
                 f"({stats['n_poisoned']}/{stats['total']} transitions)")

        return total_injected

    def compute_stealth_score(
        self,
        clean_obs: np.ndarray,       # (N, obs_dim)
        poisoned_obs: np.ndarray,    # (N, obs_dim)
    ) -> float:
        """
        Compute stealthiness: how similar are poisoned and clean observations?
        Returns SS ∈ [0, 1] where higher = more stealthy.
        """
        # KL divergence between marginal distributions (Gaussian approximation)
        mu_c, sig_c = clean_obs.mean(0),   clean_obs.std(0) + 1e-8
        mu_p, sig_p = poisoned_obs.mean(0), poisoned_obs.std(0) + 1e-8

        kl = (
            np.log(sig_p / sig_c)
            + (sig_c**2 + (mu_c - mu_p)**2) / (2 * sig_p**2)
            - 0.5
        ).sum()
        kl = float(np.clip(kl, 0, None))

        return max(0.0, 1.0 - kl)

    def get_injection_summary(self) -> Dict:
        """Return summary statistics of all injections performed."""
        if not self.injection_log:
            return {"total_injected": 0}

        rates = [log["poison_rate"] for log in self.injection_log]
        return {
            "total_episodes":     len(self.injection_log),
            "total_injected":     self.n_injected,
            "mean_poison_rate":   float(np.mean(rates)),
            "max_poison_rate":    float(np.max(rates)),
            "injection_details":  self.injection_log,
        }
