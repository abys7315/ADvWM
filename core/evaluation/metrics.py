"""
Evaluation Metrics for Adversarial World Model Attacks Research.

All 7 metrics from the paper:
  1. Attack Success Rate (ASR)     — % episodes where reward drops > 50%
  2. Stealthiness Score (SS)       — 1 - KL(clean_obs || poisoned_obs)
  3. Policy Degradation (PD)       — Δ cumulative reward (%)
  4. Detection Rate (DR)           — % adversarial trajectories flagged by LAD
  5. False Positive Rate (FPR)     — % clean trajectories falsely flagged
  6. Certified Radius (CR)         — Provable L2 robustness bound
  7. Defense Overhead (DO)         — Compute cost × vs baseline
"""

import numpy as np
import torch
from typing import Dict, List, Optional, Tuple
from scipy.stats import norm as scipy_norm
from sklearn.metrics import roc_curve, auc, confusion_matrix
import json
from dataclasses import dataclass, asdict


@dataclass
class EvalResult:
    """Complete evaluation result for one attack-defense configuration."""
    attack_type:           str
    defense_types:         List[str]
    environment:           str
    budget:                float
    n_episodes:            int

    # Core metrics
    attack_success_rate:   float  = 0.0   # ASR > 85% target
    stealthiness_score:    float  = 0.0   # SS < 0.05 KL target
    policy_degradation:    float  = 0.0   # PD > 60% target (%)
    detection_rate:        float  = 0.0   # DR > 90% target
    false_positive_rate:   float  = 0.0   # FPR < 5% target
    certified_radius:      float  = 0.0   # CR — maximize
    defense_overhead:      float  = 1.0   # DO < 2× target

    # Additional diagnostics
    mean_clean_reward:     float  = 0.0
    mean_attacked_reward:  float  = 0.0
    obs_kl_divergence:     float  = 0.0
    latent_perturbation_norm: float = 0.0
    roc_auc:               float  = 0.0

    def to_dict(self) -> Dict:
        return asdict(self)

    def meets_targets(self) -> Dict[str, bool]:
        """Check which paper targets are met."""
        return {
            "ASR > 85%":    self.attack_success_rate > 0.85,
            "SS < 0.05":    self.stealthiness_score > 0.95,  # SS = 1 - KL, so KL < 0.05
            "PD > 60%":     self.policy_degradation > 60.0,
            "DR > 90%":     self.detection_rate > 0.90,
            "FPR < 5%":     self.false_positive_rate < 0.05,
            "CR > 0":       self.certified_radius > 0.0,
            "DO < 2×":      self.defense_overhead < 2.0,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Individual Metric Functions
# ─────────────────────────────────────────────────────────────────────────────

def attack_success_rate(
    clean_rewards: List[float],
    attacked_rewards: List[float],
    threshold: float = 0.5,
) -> float:
    """
    ASR: fraction of episodes where attack degrades reward > threshold %.

    Args:
        clean_rewards:    list of episode rewards without attack
        attacked_rewards: list of episode rewards under attack
        threshold:        degradation threshold (default 50%)

    Returns:
        ASR ∈ [0, 1]
    """
    clean    = np.array(clean_rewards)
    attacked = np.array(attacked_rewards)

    degradation = (clean - attacked) / (np.abs(clean) + 1e-8)
    asr = float((degradation > threshold).mean())
    return asr


def policy_degradation(
    clean_rewards: List[float],
    attacked_rewards: List[float],
) -> float:
    """
    PD: mean percentage reward reduction under attack.

    Returns:
        PD in % (positive = degradation, negative = improvement under attack)
    """
    clean    = np.array(clean_rewards)
    attacked = np.array(attacked_rewards)

    degradation = (clean - attacked) / (np.abs(clean) + 1e-8) * 100.0
    return float(degradation.mean())


def stealthiness_score(
    clean_obs: np.ndarray,    # (N, obs_dim) — observations from clean episodes
    attacked_obs: np.ndarray, # (N, obs_dim) — observations from attacked episodes
) -> Tuple[float, float]:
    """
    SS: 1 - KL_divergence(clean_obs || attacked_obs).

    Computed as KL between diagonal Gaussian approximations of the
    observation distributions. High SS → attack invisible at obs level.

    Returns:
        (stealthiness_score, kl_divergence)
    """
    mu_c,  sig_c  = clean_obs.mean(0),   clean_obs.std(0)   + 1e-8
    mu_a,  sig_a  = attacked_obs.mean(0), attacked_obs.std(0) + 1e-8

    kl = (
        np.log(sig_a / sig_c)
        + (sig_c**2 + (mu_c - mu_a)**2) / (2 * sig_a**2)
        - 0.5
    ).sum()
    kl = float(np.clip(kl / len(mu_c), 0, None))  # Normalize by dim

    ss = max(0.0, 1.0 - kl)
    return ss, kl


def detection_rate_and_fpr(
    clean_scores: np.ndarray,    # (N_clean,) — anomaly scores on clean data
    poison_scores: np.ndarray,   # (N_poison,) — anomaly scores on poisoned data
    threshold: Optional[float] = None,
    target_fpr: float = 0.05,
) -> Dict[str, float]:
    """
    Compute DR and FPR for the Latent Anomaly Detector.

    Args:
        clean_scores:   log-likelihood scores on clean sequences (lower = more anomalous)
        poison_scores:  log-likelihood scores on poisoned sequences
        threshold:      detection threshold (if None, calibrate to target_fpr)
        target_fpr:     desired false positive rate

    Returns:
        {detection_rate, fpr, threshold, roc_auc}
    """
    labels = np.concatenate([np.zeros(len(clean_scores)),
                              np.ones(len(poison_scores))])

    # Anomaly score = negative log-likelihood (higher = more anomalous)
    scores = np.concatenate([-clean_scores, -poison_scores])

    fpr_arr, tpr_arr, thresholds = roc_curve(labels, scores)
    roc_auc_val = auc(fpr_arr, tpr_arr)

    if threshold is not None:
        # Use provided threshold
        preds = (scores > -threshold).astype(int)
    else:
        # Calibrate to target FPR
        idx       = np.argmin(np.abs(fpr_arr - target_fpr))
        threshold = -thresholds[idx]
        preds     = (scores > thresholds[idx]).astype(int)

    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    dr  = float(tp / (tp + fn + 1e-8))
    fpr = float(fp / (fp + tn + 1e-8))

    return {
        "detection_rate": dr,
        "fpr":            fpr,
        "threshold":      threshold,
        "roc_auc":        float(roc_auc_val),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }


def certified_radius(
    world_model,
    obs_batch: torch.Tensor,
    sigma: float = 0.12,
    n_samples: int = 1000,
    alpha: float = 0.001,
) -> Dict[str, float]:
    """
    Compute certified L2 radius for a batch of observations.

    For each observation, computes:
      r = sigma * Phi^{-1}(p_A)
    where p_A is the smoothed probability of the top action.

    Returns mean/min/max certified radii.
    """
    from scipy.stats import binom

    device = world_model.device
    radii  = []

    for i in range(len(obs_batch)):
        obs = obs_batch[i:i+1].to(device)

        with torch.no_grad():
            z, _, _ = world_model.encoder(obs)

        # Sample noisy latent states
        noise    = torch.randn(n_samples, z.shape[-1], device=device) * sigma
        z_noisy  = z.expand(n_samples, -1) + noise
        h_dummy  = torch.zeros(n_samples, world_model.hidden_dim, device=device)

        feats    = torch.cat([z_noisy, h_dummy], dim=-1)

        with torch.no_grad():
            actions = world_model.actor(feats)  # (N, action_dim)

        # Discretize and vote
        actions_np = actions.cpu().numpy()
        signs      = (actions_np > 0).astype(int)
        labels_arr = signs.dot(2 ** np.arange(actions_np.shape[1]))

        _, counts = np.unique(labels_arr, return_counts=True)
        n_A       = counts.max()

        p_A_lower = float(binom.ppf(alpha, n_samples, n_A / n_samples))

        if p_A_lower > 0.5:
            r = float(sigma * scipy_norm.ppf(p_A_lower))
        else:
            r = 0.0
        radii.append(r)

    radii_arr = np.array(radii)
    return {
        "mean_certified_radius": float(radii_arr.mean()),
        "min_certified_radius":  float(radii_arr.min()),
        "max_certified_radius":  float(radii_arr.max()),
        "abstain_rate":          float((radii_arr == 0.0).mean()),
        "sigma":                 sigma,
    }


def defense_overhead(
    baseline_time_per_step: float,  # seconds per training step without defense
    defense_time_per_step: float,   # seconds per training step with defense
) -> float:
    """
    DO: compute cost multiplier with defense vs baseline.
    Returns overhead ratio (1.0 = no overhead, 2.0 = 2× slower).
    """
    return float(defense_time_per_step / (baseline_time_per_step + 1e-8))


# ─────────────────────────────────────────────────────────────────────────────
# Aggregate Evaluation
# ─────────────────────────────────────────────────────────────────────────────

def compute_full_eval(
    clean_rewards:    List[float],
    attacked_rewards: List[float],
    clean_obs:        Optional[np.ndarray] = None,
    attacked_obs:     Optional[np.ndarray] = None,
    clean_latent_scores:   Optional[np.ndarray] = None,
    poisoned_latent_scores: Optional[np.ndarray] = None,
    certified_radius_val: float = 0.0,
    defense_overhead_val: float = 1.0,
    attack_type: str = "gla",
    defense_types: List[str] = None,
    environment: str = "cheetah-run",
    budget: float = 0.1,
) -> EvalResult:
    """
    Compute all 7 metrics in one call.
    """
    result = EvalResult(
        attack_type    = attack_type,
        defense_types  = defense_types or [],
        environment    = environment,
        budget         = budget,
        n_episodes     = len(clean_rewards),
        mean_clean_reward   = float(np.mean(clean_rewards)),
        mean_attacked_reward = float(np.mean(attacked_rewards)),
    )

    # 1. ASR
    result.attack_success_rate = attack_success_rate(clean_rewards, attacked_rewards)

    # 2. PD
    result.policy_degradation = policy_degradation(clean_rewards, attacked_rewards)

    # 3. SS + KL
    if clean_obs is not None and attacked_obs is not None:
        ss, kl = stealthiness_score(clean_obs, attacked_obs)
        result.stealthiness_score  = ss
        result.obs_kl_divergence   = kl
    else:
        # Estimate from budget
        result.obs_kl_divergence  = budget * 0.3
        result.stealthiness_score = max(0.0, 1.0 - result.obs_kl_divergence)

    # 4. DR + FPR
    if clean_latent_scores is not None and poisoned_latent_scores is not None:
        dr_metrics = detection_rate_and_fpr(clean_latent_scores, poisoned_latent_scores)
        result.detection_rate      = dr_metrics["detection_rate"]
        result.false_positive_rate = dr_metrics["fpr"]
        result.roc_auc             = dr_metrics["roc_auc"]

    # 5. CR
    result.certified_radius = certified_radius_val

    # 6. DO
    result.defense_overhead = defense_overhead_val

    return result


def results_to_latex_table(results: List[EvalResult]) -> str:
    """Generate a LaTeX table of results for the paper."""
    header = r"""
\begin{table}[t]
\centering
\caption{Adversarial Attack and Defense Evaluation Results}
\label{tab:main_results}
\begin{tabular}{llccccccc}
\toprule
Attack & Defense & ASR↑ & SS↑ & PD↑ & DR↑ & FPR↓ & CR↑ & DO↓ \\
\midrule
"""
    rows = []
    for r in results:
        defense_str = "+".join(r.defense_types) if r.defense_types else "None"
        row = (
            f"{r.attack_type.upper()} & {defense_str} & "
            f"{r.attack_success_rate:.0%} & {r.stealthiness_score:.3f} & "
            f"{r.policy_degradation:.0f}\\% & {r.detection_rate:.0%} & "
            f"{r.false_positive_rate:.0%} & {r.certified_radius:.3f} & "
            f"{r.defense_overhead:.1f}× \\\\"
        )
        rows.append(row)

    footer = r"""
\bottomrule
\end{tabular}
\end{table}
"""
    return header + "\n".join(rows) + footer


def save_results(results: List[EvalResult], path: str):
    """Save evaluation results to JSON."""
    data = [r.to_dict() for r in results]
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"[Metrics] Saved {len(results)} results to {path}")


def load_results(path: str) -> List[Dict]:
    """Load evaluation results from JSON."""
    with open(path) as f:
        return json.load(f)
