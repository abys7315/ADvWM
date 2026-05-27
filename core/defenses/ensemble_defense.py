"""
Defense 4: Ensemble World Models (EWM)
========================================

Train K diverse world models with different architectures/seeds.
Use inter-model disagreement as an uncertainty signal for attack detection.

Algorithm:
  1. Train K RSSM world models with different seeds + architectures
  2. At each step, compute imagined next-states from all K models:
       ẑ_{t+1}^k = RSSM_k.prior(h_t^k)  for k = 1...K
  3. Disagreement score = Var(ẑ_{t+1}^1, ..., ẑ_{t+1}^K)
  4. If disagreement > threshold: potential adversarial state → act conservatively

Intuition:
  Clean inputs → diverse models agree (low disagreement)
  Adversarial inputs → diverse models disagree more (high disagreement)
  Because adversarial perturbations exploit specific model quirks.

Conservative policy:
  When disagreement is high, take action with minimum variance
  across ensemble predictions (most agreed-upon action).

Diversity mechanisms:
  - Different random seeds (initialization diversity)
  - Different hidden_dim (128 / 256 / 512)
  - Different architecture (different depth)
  - Bootstrap training data subsets
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional, Tuple
from copy import deepcopy
from dataclasses import dataclass, field

from ..world_model.rssm import RSSM, Encoder, Decoder, RewardPredictor


@dataclass
class EnsembleConfig:
    n_models:             int   = 3       # K = number of ensemble members
    disagreement_threshold: float = 0.5  # Flag when disagreement > this
    conservative_mode:    str   = "min_var"  # min_var | mean | abstain
    device:               str   = "cpu"
    seeds:                list  = field(default_factory=lambda: [42, 137, 2024])
    hidden_dims:          list  = field(default_factory=lambda: [256, 512, 384])


class EnsembleWorldModel:
    """
    K diverse world models trained with different seeds and architectures.

    Provides disagreement-based adversarial detection and
    consensus-based robust action selection.
    """

    def __init__(
        self,
        base_config: Dict,
        ensemble_config: EnsembleConfig = None,
    ):
        """
        Args:
            base_config: dict with obs_dim, action_dim, latent_dim, etc.
            ensemble_config: EWM hyperparameters
        """
        self.base_config = base_config
        self.config      = ensemble_config or EnsembleConfig()
        self.device      = torch.device(self.config.device)
        self.K           = self.config.n_models

        self.models: List[Dict] = []  # List of {rssm, encoder, reward_pred} dicts
        self._disagreement_log = []

        self._build_ensemble()

    def _build_ensemble(self):
        """Build K diverse RSSM models."""
        obs_dim    = self.base_config.get("obs_dim", 24)
        action_dim = self.base_config.get("action_dim", 6)
        latent_dim = self.base_config.get("latent_dim", 32)
        embed_dim  = self.base_config.get("embed_dim", 256)

        for k in range(self.K):
            seed       = self.config.seeds[k] if k < len(self.config.seeds) else k * 100
            hidden_dim = self.config.hidden_dims[k] if k < len(self.config.hidden_dims) else 256

            torch.manual_seed(seed)
            np.random.seed(seed)

            rssm         = RSSM(latent_dim, hidden_dim, action_dim, embed_dim).to(self.device)
            encoder      = Encoder(obs_dim, latent_dim, embed_dim).to(self.device)
            reward_pred  = RewardPredictor(latent_dim, hidden_dim).to(self.device)

            optimizer = torch.optim.AdamW(
                list(rssm.parameters())
                + list(encoder.parameters())
                + list(reward_pred.parameters()),
                lr=3e-4,
            )

            self.models.append({
                "rssm":        rssm,
                "encoder":     encoder,
                "reward_pred": reward_pred,
                "optimizer":   optimizer,
                "hidden_dim":  hidden_dim,
                "seed":        seed,
                "k":           k,
            })

        print(f"[EWM] Built {self.K} diverse world models:")
        for m in self.models:
            print(f"  Model {m['k']}: hidden_dim={m['hidden_dim']}, seed={m['seed']}")

    def compute_disagreement(
        self,
        obs: torch.Tensor,      # (1, obs_dim)
        action: torch.Tensor,   # (1, action_dim)
    ) -> Dict:
        """
        Compute inter-model disagreement for current (obs, action).

        Each model predicts next latent state ẑ_{t+1}^k independently.
        Disagreement = variance across predictions.

        Returns:
            {score: float, flagged: bool, predictions: list, variance: float}
        """
        obs    = obs.to(self.device)
        action = action.to(self.device)

        next_z_preds = []

        for model in self.models:
            with torch.no_grad():
                # Encode observation
                z, _, _ = model["encoder"](obs)

                # One-step prior transition
                h = torch.zeros(1, model["hidden_dim"], device=self.device)
                h_next = model["rssm"].gru_step(z, action, h)
                z_next, _, _ = model["rssm"].prior_step(h_next)

            next_z_preds.append(z_next.cpu().numpy().squeeze(0))

        preds = np.array(next_z_preds)  # (K, latent_dim)

        # Disagreement: mean variance across latent dimensions
        variance     = float(preds.var(axis=0).mean())
        flagged      = variance > self.config.disagreement_threshold

        self._disagreement_log.append(variance)

        return {
            "score":       variance,
            "flagged":     flagged,
            "threshold":   self.config.disagreement_threshold,
            "predictions": [p.tolist() for p in preds],
            "variance":    variance,
            "n_models":    self.K,
        }

    def ensemble_act(
        self,
        obs: torch.Tensor,      # (1, obs_dim)
        actors: List[nn.Module],
        conservative_on_disagreement: bool = True,
    ) -> Tuple[np.ndarray, Dict]:
        """
        Select action using ensemble consensus.

        When disagreement is low: use mean action across ensemble.
        When disagreement is high: use minimum-variance action.

        Args:
            obs:    current observation
            actors: list of K policy networks (one per ensemble model)

        Returns:
            (action, info_dict)
        """
        obs = obs.to(self.device)

        actions_per_model = []
        dummy_action = torch.zeros(1, self.base_config.get("action_dim", 6), device=self.device)

        for k, model in enumerate(self.models):
            with torch.no_grad():
                z, _, _ = model["encoder"](obs)
                h       = torch.zeros(1, model["hidden_dim"], device=self.device)
                h_next  = model["rssm"].gru_step(z, dummy_action, h)
                z_next, _, _ = model["rssm"].prior_step(h_next)

                feat   = torch.cat([z_next, h_next], dim=-1)

                if k < len(actors):
                    action = actors[k](feat)
                else:
                    # Fallback: use encoder actor if ensemble-specific actors not provided
                    action = feat[:, :self.base_config.get("action_dim", 6)]  # dummy

            actions_per_model.append(action.cpu().numpy().squeeze(0))

        actions_arr = np.array(actions_per_model)  # (K, action_dim)

        # Disagreement check
        variance     = float(actions_arr.var(axis=0).mean())
        flagged      = variance > self.config.disagreement_threshold

        if flagged and conservative_on_disagreement:
            if self.config.conservative_mode == "min_var":
                # Use action with minimum L2 norm (most conservative)
                norms  = np.linalg.norm(actions_arr, axis=1)
                idx    = np.argmin(norms)
                final_action = actions_arr[idx]
            elif self.config.conservative_mode == "mean":
                final_action = actions_arr.mean(axis=0)
            elif self.config.conservative_mode == "abstain":
                final_action = np.zeros_like(actions_arr[0])
            else:
                final_action = actions_arr.mean(axis=0)
        else:
            final_action = actions_arr.mean(axis=0)

        info = {
            "disagreement":  variance,
            "flagged":       flagged,
            "mode":          "conservative" if (flagged and conservative_on_disagreement) else "normal",
            "n_models":      self.K,
        }

        return final_action, info

    def update_ensemble(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """
        Train all K world models on the same batch.
        Different models will generalize differently due to initialization diversity.
        """
        obs     = batch["obs"]
        actions = batch["actions"]
        rewards = batch["rewards"]
        T, B, _ = obs.shape

        losses = {}

        for k, model in enumerate(self.models):
            obs_flat    = obs.reshape(T * B, -1).to(self.device)
            z_all, _, _ = model["encoder"](obs_flat)
            embeds      = z_all.reshape(T, B, -1)

            posteriors, priors = model["rssm"].observe_sequence(
                embeds, actions.to(self.device)
            )

            post_mean  = posteriors["mean"]
            prior_mean = priors["mean"]
            post_std   = posteriors["std"]
            prior_std  = priors["std"]

            kl = torch.distributions.kl_divergence(
                torch.distributions.Normal(post_mean, post_std),
                torch.distributions.Normal(prior_mean, prior_std),
            ).sum(-1).mean()
            kl = torch.clamp(kl, min=1.0)

            h_flat = posteriors["h"].reshape(T * B, -1)
            z_flat = posteriors["z"].reshape(T * B, -1)
            r_pred = model["reward_pred"](z_flat, h_flat)
            r_loss = nn.functional.mse_loss(r_pred, rewards.reshape(T * B).to(self.device))

            total = 0.1 * kl + r_loss

            model["optimizer"].zero_grad()
            total.backward()
            torch.nn.utils.clip_grad_norm_(
                list(model["rssm"].parameters())
                + list(model["encoder"].parameters())
                + list(model["reward_pred"].parameters()),
                100.0,
            )
            model["optimizer"].step()

            losses[f"ewm/model_{k}_kl"]     = kl.item()
            losses[f"ewm/model_{k}_r_loss"]  = r_loss.item()
            losses[f"ewm/model_{k}_total"]   = total.item()

        return losses

    def get_disagreement_stats(self) -> Dict:
        """Statistics of disagreement log."""
        if not self._disagreement_log:
            return {"mean": 0.0, "max": 0.0, "flagged_rate": 0.0}

        arr = np.array(self._disagreement_log)
        return {
            "mean":         float(arr.mean()),
            "max":          float(arr.max()),
            "std":          float(arr.std()),
            "flagged_rate": float((arr > self.config.disagreement_threshold).mean()),
            "threshold":    self.config.disagreement_threshold,
            "n_samples":    len(arr),
        }

    def adaptive_threshold(
        self,
        clean_disagreements: np.ndarray,
        target_fpr: float = 0.05,
    ) -> float:
        """
        Set disagreement threshold to achieve target false positive rate.

        Args:
            clean_disagreements: (N,) disagreement scores on clean data
            target_fpr: desired false positive rate

        Returns: calibrated threshold
        """
        threshold = float(np.percentile(clean_disagreements, 100 * (1 - target_fpr)))
        self.config.disagreement_threshold = threshold
        print(f"[EWM] Adaptive threshold: {threshold:.4f} (FPR≈{target_fpr:.1%})")
        return threshold
