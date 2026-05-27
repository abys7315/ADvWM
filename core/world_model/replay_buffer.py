"""
Replay Buffer with poisoning support for adversarial experiments.

Features:
  - Circular buffer with configurable capacity
  - Poison injection API (Attack Vector 3 — Replay Buffer Poisoning)
  - Sample provenance tracking (clean vs poisoned)
  - Sequence sampling for RSSM training (TBPTT-style)
"""

import torch
import numpy as np
from typing import Dict, Optional, Tuple
from collections import deque
import random


class ReplayBuffer:
    """
    Replay buffer that stores environment transitions and supports
    adversarial poisoning injection.

    Each stored transition:
        obs      : observation at time t
        action   : action taken at time t
        reward   : reward received
        next_obs : observation at time t+1
        done     : episode termination flag
        poisoned : whether this transition was injected by an attacker
    """

    def __init__(
        self,
        capacity: int = 100_000,
        obs_dim: int = 24,
        action_dim: int = 6,
        sequence_length: int = 50,
        device: str = "cpu",
    ):
        self.capacity        = capacity
        self.obs_dim         = obs_dim
        self.action_dim      = action_dim
        self.sequence_length = sequence_length
        self.device          = torch.device(device)

        # Circular buffer storage
        self.obs      = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions  = np.zeros((capacity, action_dim), dtype=np.float32)
        self.rewards  = np.zeros(capacity, dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.dones    = np.zeros(capacity, dtype=bool)
        self.poisoned = np.zeros(capacity, dtype=bool)  # provenance tracking

        # Episode boundary tracking (for sequence sampling)
        self.episode_ends = []

        self.ptr   = 0
        self.size  = 0
        self.n_poisoned = 0
        self.n_clean    = 0

    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        poisoned: bool = False,
    ):
        """Add a single transition to the buffer."""
        idx = self.ptr

        self.obs[idx]      = obs
        self.actions[idx]  = action
        self.rewards[idx]  = reward
        self.next_obs[idx] = next_obs
        self.dones[idx]    = done
        self.poisoned[idx] = poisoned

        if poisoned:
            self.n_poisoned += 1
        else:
            self.n_clean += 1

        if done:
            self.episode_ends.append(idx)

        self.ptr  = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def add_episode(self, episode: Dict[str, np.ndarray], poisoned: bool = False):
        """
        Add a full episode (dict of arrays) to the buffer.
        Keys: obs, actions, rewards, next_obs, dones
        """
        T = len(episode["rewards"])
        for t in range(T):
            self.add(
                obs      = episode["obs"][t],
                action   = episode["actions"][t],
                reward   = episode["rewards"][t],
                next_obs = episode["next_obs"][t],
                done     = episode["dones"][t],
                poisoned = poisoned,
            )

    def inject_poisoned_transitions(
        self,
        poisoned_obs: np.ndarray,
        poisoned_actions: np.ndarray,
        poisoned_rewards: np.ndarray,
        poisoned_next_obs: np.ndarray,
    ):
        """
        Attack Vector 3: Inject crafted adversarial transitions into the buffer.
        These transitions look like valid experiences but have perturbed dynamics.

        Args:
            poisoned_obs:      (N, obs_dim) — crafted observations
            poisoned_actions:  (N, action_dim) — crafted actions
            poisoned_rewards:  (N,) — manipulated rewards
            poisoned_next_obs: (N, obs_dim) — crafted next observations

        Note: Poisoned transitions are marked with poisoned=True for tracking,
              but a real attacker wouldn't mark them — we track for evaluation only.
        """
        N = len(poisoned_rewards)
        for i in range(N):
            self.add(
                obs      = poisoned_obs[i],
                action   = poisoned_actions[i],
                reward   = poisoned_rewards[i],
                next_obs = poisoned_next_obs[i],
                done     = False,
                poisoned = True,
            )
        return N

    def sample(self, batch_size: int) -> Dict[str, torch.Tensor]:
        """
        Sample a batch of individual transitions (for diagnostic purposes).
        """
        assert self.size >= batch_size, "Not enough transitions in buffer"

        idx = np.random.randint(0, self.size, size=batch_size)
        return self._idx_to_batch(idx)

    def sample_sequences(
        self, batch_size: int, seq_len: Optional[int] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Sample sequences of transitions for RSSM training.
        Each sequence is a contiguous chunk of transitions.

        Returns tensors shaped (seq_len, batch_size, dim).
        """
        seq_len = seq_len or self.sequence_length
        assert self.size >= seq_len, "Buffer too small for sequence sampling"

        starts = np.random.randint(0, self.size - seq_len, size=batch_size)

        obs      = np.stack([self.obs[s:s+seq_len]      for s in starts], axis=1)
        actions  = np.stack([self.actions[s:s+seq_len]  for s in starts], axis=1)
        rewards  = np.stack([self.rewards[s:s+seq_len]  for s in starts], axis=1)
        next_obs = np.stack([self.next_obs[s:s+seq_len] for s in starts], axis=1)
        dones    = np.stack([self.dones[s:s+seq_len]    for s in starts], axis=1)
        poisoned = np.stack([self.poisoned[s:s+seq_len] for s in starts], axis=1)

        return {
            "obs":      torch.FloatTensor(obs).to(self.device),
            "actions":  torch.FloatTensor(actions).to(self.device),
            "rewards":  torch.FloatTensor(rewards).to(self.device),
            "next_obs": torch.FloatTensor(next_obs).to(self.device),
            "dones":    torch.BoolTensor(dones).to(self.device),
            "poisoned": torch.BoolTensor(poisoned).to(self.device),
        }

    def get_poisoning_stats(self) -> Dict[str, float]:
        """Return statistics about buffer poisoning level."""
        if self.size == 0:
            return {"poison_rate": 0.0, "n_clean": 0, "n_poisoned": 0}

        actual_poisoned = self.poisoned[:self.size].sum()
        return {
            "poison_rate":   float(actual_poisoned) / self.size,
            "n_clean":       int(self.size - actual_poisoned),
            "n_poisoned":    int(actual_poisoned),
            "total":         self.size,
        }

    def _idx_to_batch(self, idx: np.ndarray) -> Dict[str, torch.Tensor]:
        return {
            "obs":      torch.FloatTensor(self.obs[idx]).to(self.device),
            "actions":  torch.FloatTensor(self.actions[idx]).to(self.device),
            "rewards":  torch.FloatTensor(self.rewards[idx]).to(self.device),
            "next_obs": torch.FloatTensor(self.next_obs[idx]).to(self.device),
            "dones":    torch.BoolTensor(self.dones[idx]).to(self.device),
            "poisoned": torch.BoolTensor(self.poisoned[idx]).to(self.device),
        }

    def __len__(self):
        return self.size
