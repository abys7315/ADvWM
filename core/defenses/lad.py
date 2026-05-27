"""
Defense 2: Latent Anomaly Detection (LAD)
==========================================

Train a Normalizing Flow on clean latent trajectories.
At inference, flag sequences with anomalously low log-likelihood.

Pipeline:
  1. Train RealNVP normalizing flow F on clean latent trajectories
  2. At inference: compute log p_F(ẑ_{t:t+H}) for each imagined sequence
  3. If log p < threshold τ: flag as anomalous → revert to safe policy
  4. Threshold τ calibrated via ROC curve on held-out poisoned trajectories
  5. Target: 91% detection rate at 5% false positive rate

Architecture (RealNVP):
  Simple coupling layers with affine transformations.
  Input: flattened latent sequence (H × latent_dim)
  Output: log-likelihood under the clean distribution

Reference:
  Dinh et al. (2017) "Density estimation using Real-valued Non-Volume Preserving"
  Applied to latent space anomaly detection for RSSM.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Optional, List, Tuple
from dataclasses import dataclass
from sklearn.metrics import roc_curve, auc


# ─────────────────────────────────────────────────────────────────────────────
# RealNVP Coupling Layer
# ─────────────────────────────────────────────────────────────────────────────

class AffineCouplingLayer(nn.Module):
    """
    Affine coupling layer for RealNVP.
    Splits input in half, applies affine transformation to second half.
    """

    def __init__(self, input_dim: int, hidden_dim: int = 128):
        super().__init__()
        half_dim  = input_dim // 2
        self.net_s = nn.Sequential(
            nn.Linear(half_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, input_dim - half_dim),
            nn.Tanh(),  # Bound scale for training stability
        )
        self.net_t = nn.Sequential(
            nn.Linear(half_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, input_dim - half_dim),
        )
        self.half_dim = half_dim

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass: x → z, with log_det_jacobian"""
        x1, x2 = x[:, :self.half_dim], x[:, self.half_dim:]
        s = self.net_s(x1)
        t = self.net_t(x1)
        z2 = x2 * torch.exp(s) + t
        z  = torch.cat([x1, z2], dim=-1)
        log_det = s.sum(dim=-1)
        return z, log_det

    def inverse(self, z: torch.Tensor) -> torch.Tensor:
        """Inverse pass: z → x (for sampling)"""
        z1, z2 = z[:, :self.half_dim], z[:, self.half_dim:]
        s = self.net_s(z1)
        t = self.net_t(z1)
        x2 = (z2 - t) * torch.exp(-s)
        return torch.cat([z1, x2], dim=-1)


class PermutationLayer(nn.Module):
    """Fixed random permutation between coupling layers."""

    def __init__(self, dim: int):
        super().__init__()
        perm = torch.randperm(dim)
        self.register_buffer("perm", perm)
        self.register_buffer("perm_inv", torch.argsort(perm))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return x[:, self.perm], torch.zeros(x.shape[0], device=x.device)

    def inverse(self, z: torch.Tensor) -> torch.Tensor:
        return z[:, self.perm_inv]


# ─────────────────────────────────────────────────────────────────────────────
# RealNVP Normalizing Flow
# ─────────────────────────────────────────────────────────────────────────────

class RealNVP(nn.Module):
    """
    RealNVP normalizing flow for density estimation.
    Used to model the distribution of clean latent trajectories.
    """

    def __init__(
        self,
        input_dim: int,
        n_flows: int  = 8,
        hidden_dim: int = 128,
    ):
        super().__init__()
        self.input_dim = input_dim

        self.layers = nn.ModuleList()
        for i in range(n_flows):
            self.layers.append(AffineCouplingLayer(input_dim, hidden_dim))
            if i < n_flows - 1:
                self.layers.append(PermutationLayer(input_dim))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute log p(x) under learned distribution.
        Returns: (z, log_prob)
        """
        log_det_sum = torch.zeros(x.shape[0], device=x.device)

        for layer in self.layers:
            x, log_det = layer(x)
            log_det_sum += log_det

        # Log-likelihood under standard normal base distribution
        log_pz = -0.5 * (x.pow(2) + np.log(2 * np.pi)).sum(dim=-1)
        log_px = log_pz + log_det_sum
        return x, log_px

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        _, log_px = self.forward(x)
        return log_px

    def sample(self, n: int, device: torch.device) -> torch.Tensor:
        """Sample from the learned distribution (for visualization)."""
        z = torch.randn(n, self.input_dim, device=device)
        for layer in reversed(self.layers):
            z = layer.inverse(z)
        return z


# ─────────────────────────────────────────────────────────────────────────────
# Latent Anomaly Detector
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class LADConfig:
    sequence_length:  int   = 10    # Length of latent sequences to evaluate
    n_flows:          int   = 8     # Number of RealNVP coupling layers
    hidden_dim:       int   = 128   # Hidden dim in coupling networks
    n_epochs:         int   = 50    # Training epochs
    batch_size:       int   = 64    # Training batch size
    learning_rate:    float = 1e-3
    target_fpr:       float = 0.05  # Calibrate threshold at this FPR
    device:           str   = "cpu"


class LAD:
    """
    Latent Anomaly Detection using Normalizing Flows.

    Training:
      1. Collect latent sequences from clean world model rollouts
      2. Train RealNVP to maximize log p(z_{t:t+H}) under clean distribution

    Inference:
      1. For each imagined sequence, compute log p(ẑ_{t:t+H})
      2. If log p < τ: flag as anomalous (potential adversarial attack)
      3. Safe policy: if flagged, revert to conservative/safe action

    Calibration:
      Threshold τ is calibrated on held-out clean + poisoned data
      to achieve target FPR (default 5%).
    """

    def __init__(self, config: LADConfig = None):
        self.config  = config or LADConfig()
        self.device  = torch.device(self.config.device)
        self.flow    = None  # Initialized on first training
        self.threshold = None  # Set after calibration
        self._is_trained = False
        self._train_log  = []

    def _build_flow(self, input_dim: int):
        self.flow = RealNVP(
            input_dim  = input_dim,
            n_flows    = self.config.n_flows,
            hidden_dim = self.config.hidden_dim,
        ).to(self.device)
        self.optimizer = torch.optim.Adam(self.flow.parameters(), lr=self.config.learning_rate)

    def extract_latent_sequences(
        self,
        world_model,
        replay_buffer,
        n_sequences: int = 512,
    ) -> np.ndarray:
        """
        Extract latent sequences from the world model for training the flow.

        Returns: (n_sequences, seq_len * latent_dim)
        """
        seq_len = self.config.sequence_length
        latent_dim = world_model.latent_dim

        sequences = []
        device    = world_model.device

        for _ in range(n_sequences // 16 + 1):
            batch = replay_buffer.sample_sequences(
                batch_size=min(16, n_sequences - len(sequences)),
                seq_len=seq_len,
            )
            obs     = batch["obs"]     # (T, B, obs_dim)
            actions = batch["actions"]
            T, B, _ = obs.shape

            with torch.no_grad():
                obs_flat   = obs.reshape(T * B, -1)
                z_all, _,_ = world_model.encoder(obs_flat)
                embeds     = z_all.reshape(T, B, -1)
                posteriors, _ = world_model.rssm.observe_sequence(embeds, actions)

                # Extract latent z sequences (T, B, latent_dim)
                z_seqs = posteriors["z"]  # (T, B, latent_dim)

                for b in range(B):
                    seq = z_seqs[:, b, :].cpu().numpy()  # (T, latent_dim)
                    sequences.append(seq.flatten())

            if len(sequences) >= n_sequences:
                break

        sequences = np.array(sequences[:n_sequences])  # (N, T*latent_dim)
        return sequences

    def train(
        self,
        clean_sequences: np.ndarray,  # (N, input_dim)
        verbose: bool = True,
    ) -> List[float]:
        """
        Train normalizing flow on clean latent sequences.

        Args:
            clean_sequences: (N, input_dim) — flattened latent sequences
            verbose: print training progress

        Returns:
            training losses per epoch
        """
        input_dim = clean_sequences.shape[1]
        self._build_flow(input_dim)

        dataset = torch.FloatTensor(clean_sequences)
        losses  = []

        for epoch in range(self.config.n_epochs):
            # Shuffle
            idx   = torch.randperm(len(dataset))
            total_loss = 0.0
            n_batches  = 0

            for i in range(0, len(dataset), self.config.batch_size):
                batch = dataset[idx[i:i + self.config.batch_size]].to(self.device)

                self.optimizer.zero_grad()
                log_prob = self.flow.log_prob(batch)
                loss     = -log_prob.mean()  # NLL loss

                loss.backward()
                nn.utils.clip_grad_norm_(self.flow.parameters(), 1.0)
                self.optimizer.step()

                total_loss += loss.item()
                n_batches  += 1

            mean_loss = total_loss / n_batches
            losses.append(mean_loss)

            if verbose and (epoch + 1) % 10 == 0:
                print(f"[LAD] Epoch {epoch+1}/{self.config.n_epochs}: NLL={mean_loss:.4f}")
                self._train_log.append(f"Epoch {epoch+1}: NLL={mean_loss:.4f}")

        self._is_trained = True
        return losses

    def calibrate_threshold(
        self,
        clean_sequences: np.ndarray,    # (N_clean, input_dim)
        poisoned_sequences: np.ndarray, # (N_poison, input_dim)
    ) -> Tuple[float, float, float]:
        """
        Calibrate detection threshold via ROC curve.

        Returns:
            (threshold, detection_rate, false_positive_rate)
            at the target FPR.
        """
        assert self._is_trained, "Train LAD before calibration"

        clean_scores   = self.score_sequences(clean_sequences)
        poison_scores  = self.score_sequences(poisoned_sequences)

        # Labels: 0 = clean, 1 = poisoned
        labels = np.concatenate([np.zeros(len(clean_scores)),
                                 np.ones(len(poison_scores))])
        scores = np.concatenate([-clean_scores, -poison_scores])  # negate for anomaly score

        fpr_arr, tpr_arr, thresholds = roc_curve(labels, scores)
        roc_auc = auc(fpr_arr, tpr_arr)

        # Find threshold closest to target FPR
        target_fpr = self.config.target_fpr
        idx        = np.argmin(np.abs(fpr_arr - target_fpr))

        self.threshold = -thresholds[idx]  # Convert back to log_prob threshold
        achieved_dr  = float(tpr_arr[idx])
        achieved_fpr = float(fpr_arr[idx])

        print(f"[LAD] Calibrated: threshold={self.threshold:.3f}, "
              f"DR={achieved_dr:.1%}, FPR={achieved_fpr:.1%}, AUC={roc_auc:.3f}")
        return self.threshold, achieved_dr, achieved_fpr

    def score_sequences(self, sequences: np.ndarray) -> np.ndarray:
        """
        Compute log p(x) for each sequence.
        Returns: (N,) — log-likelihood scores (higher = more normal)
        """
        assert self._is_trained, "Train LAD before scoring"
        self.flow.eval()

        all_scores = []
        batch_size = 64

        with torch.no_grad():
            for i in range(0, len(sequences), batch_size):
                batch  = torch.FloatTensor(sequences[i:i+batch_size]).to(self.device)
                scores = self.flow.log_prob(batch).cpu().numpy()
                all_scores.append(scores)

        self.flow.train()
        return np.concatenate(all_scores)

    def detect(
        self,
        latent_sequence: torch.Tensor,   # (T, latent_dim) or (1, T*latent_dim)
        return_score: bool = False,
    ) -> Dict:
        """
        Detect anomalous latent sequences at inference time.

        Args:
            latent_sequence: latent states from imagined rollout
            return_score:    if True, also return raw log-likelihood

        Returns:
            {flagged: bool, anomaly_score: float, log_prob: float, threshold: float}
        """
        assert self._is_trained, "Train LAD before detection"
        assert self.threshold is not None, "Calibrate threshold before detection"

        # Flatten to (1, T*latent_dim)
        if latent_sequence.dim() == 2:
            x = latent_sequence.flatten().unsqueeze(0).to(self.device)
        else:
            x = latent_sequence.to(self.device)

        with torch.no_grad():
            log_prob = self.flow.log_prob(x).item()

        flagged       = log_prob < self.threshold
        anomaly_score = self.threshold - log_prob  # Positive when anomalous

        return {
            "flagged":       flagged,
            "anomaly_score": float(anomaly_score),
            "log_prob":      float(log_prob),
            "threshold":     float(self.threshold),
        }

    def save(self, path: str):
        """Save trained flow and threshold."""
        assert self._is_trained, "Train before saving"
        torch.save({
            "flow_state":  self.flow.state_dict(),
            "threshold":   self.threshold,
            "config":      self.config,
            "input_dim":   self.flow.input_dim,
        }, path)
        print(f"[LAD] Saved to {path}")

    def load(self, path: str):
        """Load trained flow and threshold."""
        ckpt = torch.load(path, map_location=self.device)
        self._build_flow(ckpt["input_dim"])
        self.flow.load_state_dict(ckpt["flow_state"])
        self.threshold  = ckpt["threshold"]
        self.config     = ckpt["config"]
        self._is_trained = True
        print(f"[LAD] Loaded from {path} (threshold={self.threshold:.3f})")
