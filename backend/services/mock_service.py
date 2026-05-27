"""
Mock Experiment Service
=======================
Provides all simulated data for the Adversarial World Model research backend.
No real ML or RL training is performed; all outputs are statistically realistic
approximations of what the paper would produce.
"""

import math
import random
import time
from typing import List, Dict, Any, Optional

import numpy as np

from models.schemas import (
    MetricsSummary,
    LatentPoint,
    LatentTrajectory,
    RewardTimelinePoint,
)


# ─── Seed for reproducibility ──────────────────────────────────────────────────
_RNG_SEED = 42
_rng = np.random.default_rng(_RNG_SEED)


# ─── Per-attack baseline parameters (paper Table 2) ───────────────────────────
_ATTACK_PARAMS: Dict[str, Dict[str, float]] = {
    "gla": {
        "final_asr": 0.87,
        "stealthiness_base": 0.021,
        "pd_final": 0.74,
        "onset_episode": 5,
        "sigmoid_k": 0.15,
    },
    "gan": {
        "final_asr": 0.79,
        "stealthiness_base": 0.038,
        "pd_final": 0.68,
        "onset_episode": 8,
        "sigmoid_k": 0.12,
    },
    "replay": {
        "final_asr": 0.71,
        "stealthiness_base": 0.062,
        "pd_final": 0.59,
        "onset_episode": 12,
        "sigmoid_k": 0.10,
    },
    "temporal": {
        "final_asr": 0.83,
        "stealthiness_base": 0.019,
        "pd_final": 0.70,
        "onset_episode": 6,
        "sigmoid_k": 0.14,
    },
}

_DEFENSE_PARAMS: Dict[str, Dict[str, float]] = {
    "lad": {
        "detection_rate": 0.91,
        "fpr": 0.04,
        "overhead": 1.08,
        "certified_radius": 0.0,
    },
    "certified": {
        "detection_rate": 0.78,
        "fpr": 0.01,
        "overhead": 1.45,
        "certified_radius": 0.23,
    },
    "ensemble": {
        "detection_rate": 0.85,
        "fpr": 0.06,
        "overhead": 1.31,
        "certified_radius": 0.0,
    },
    "awmt": {
        "detection_rate": 0.88,
        "fpr": 0.03,
        "overhead": 1.23,
        "certified_radius": 0.0,
    },
}


def _sigmoid(x: float, k: float = 1.0, x0: float = 0.0) -> float:
    """Numerically stable sigmoid."""
    exp_val = math.exp(-k * (x - x0))
    return 1.0 / (1.0 + exp_val)


class MockExperimentService:
    """Central service producing all mock experiment data."""

    def __init__(self) -> None:
        self.current_attack: Optional[str] = None
        self.current_budget: float = 0.05
        self.current_environment: str = "carla"
        self.is_running: bool = False
        self.episode: int = 0
        self.max_episodes: int = 100
        self.active_defenses: List[str] = []
        self.experiment_store: Dict[str, Dict[str, Any]] = {}
        self._start_time: float = 0.0

        # Pre-generate some default latent points
        self._default_clean_points = self._gen_clean_latent(230)
        self._default_poisoned_points = self._gen_poisoned_latent(70)

    # ── Latent trajectory ────────────────────────────────────────────────────

    def _gen_clean_latent(self, n: int) -> List[Dict[str, Any]]:
        """Generate n clean latent points as Gaussian clusters."""
        rng = np.random.default_rng(_RNG_SEED)
        # 5 natural behavior clusters
        cluster_centers = [
            (1.5, 2.0),
            (-2.0, 1.0),
            (0.5, -2.5),
            (-1.5, -1.5),
            (3.0, -0.5),
        ]
        points: List[Dict[str, Any]] = []
        per_cluster = n // len(cluster_centers)
        remainder = n % len(cluster_centers)
        timestep = 0
        for i, (cx, cy) in enumerate(cluster_centers):
            count = per_cluster + (1 if i < remainder else 0)
            xs = rng.normal(cx, 0.45, count)
            ys = rng.normal(cy, 0.45, count)
            for x, y in zip(xs, ys):
                reward = float(rng.uniform(650, 900))
                latent_norm = float(rng.uniform(0.8, 1.4))
                points.append(
                    {
                        "x": float(x),
                        "y": float(y),
                        "poisoned": False,
                        "timestep": timestep,
                        "reward": round(reward, 2),
                        "latent_norm": round(latent_norm, 4),
                    }
                )
                timestep += 1
        return points

    def _gen_poisoned_latent(self, n: int) -> List[Dict[str, Any]]:
        """Generate n poisoned latent points forming an outlier cluster."""
        rng = np.random.default_rng(_RNG_SEED + 99)
        # Poisoned cluster far from normal behaviour
        cx, cy = 5.5, 4.2
        xs = rng.normal(cx, 0.6, n)
        ys = rng.normal(cy, 0.6, n)
        points: List[Dict[str, Any]] = []
        for i, (x, y) in enumerate(zip(xs, ys)):
            reward = float(rng.uniform(80, 250))
            latent_norm = float(rng.uniform(2.1, 3.5))
            points.append(
                {
                    "x": float(x),
                    "y": float(y),
                    "poisoned": True,
                    "timestep": 230 + i,
                    "reward": round(reward, 2),
                    "latent_norm": round(latent_norm, 4),
                }
            )
        return points

    def generate_latent_trajectory(
        self,
        n_points: int = 300,
        poisoned_fraction: float = 0.0,
    ) -> LatentTrajectory:
        """
        Return a t-SNE-like 2D latent trajectory.

        Parameters
        ----------
        n_points          : total number of points
        poisoned_fraction : fraction of points that are poisoned (0.0 – 1.0)
        """
        poisoned_fraction = max(0.0, min(1.0, poisoned_fraction))
        n_poisoned = int(n_points * poisoned_fraction)
        n_clean = n_points - n_poisoned

        # Sub-sample from pre-generated pools (with replacement if needed)
        rng = np.random.default_rng(_RNG_SEED + int(poisoned_fraction * 1000))
        clean_indices = rng.choice(len(self._default_clean_points), size=n_clean, replace=True)
        clean_pts = [self._default_clean_points[i] for i in clean_indices]

        poisoned_pts: List[Dict[str, Any]] = []
        if n_poisoned > 0:
            p_indices = rng.choice(len(self._default_poisoned_points), size=n_poisoned, replace=True)
            poisoned_pts = [self._default_poisoned_points[i] for i in p_indices]

        all_pts = clean_pts + poisoned_pts
        rng.shuffle(all_pts)  # type: ignore[arg-type]

        # Re-assign sequential timesteps
        for t, pt in enumerate(all_pts):
            pt = dict(pt)
            pt["timestep"] = t
            all_pts[t] = pt

        return LatentTrajectory(
            points=[LatentPoint(**p) for p in all_pts],
            n_clean=n_clean,
            n_poisoned=n_poisoned,
            attack_type=self.current_attack,
            environment=self.current_environment,
        )

    # ── Attack simulation ─────────────────────────────────────────────────────

    def simulate_attack_step(
        self,
        attack_type: str,
        budget: float,
        episode: int,
    ) -> Dict[str, Any]:
        """
        Produce realistic metrics for a single training episode.

        The ASR follows a sigmoid growth curve, reaching ~final_asr at the
        end of max_episodes. Stealthiness has mild random jitter. Policy
        degradation tracks ASR with a slight lag.
        """
        params = _ATTACK_PARAMS.get(attack_type, _ATTACK_PARAMS["gla"])
        max_ep = self.max_episodes
        onset = params["onset_episode"]

        # Normalised progress (0→1) after onset
        progress = max(0.0, (episode - onset) / max(1, max_ep - onset))

        # ASR: sigmoid with budget scaling
        budget_scale = 0.7 + (budget - 0.01) / (0.5 - 0.01) * 0.6   # 0.7 – 1.3
        raw_asr = _sigmoid(progress, k=8.0, x0=0.45) * params["final_asr"] * budget_scale
        asr = min(0.99, max(0.0, raw_asr + random.gauss(0, 0.005)))

        # Stealthiness: small positional noise + budget cost
        stealthiness = params["stealthiness_base"] * (1 + budget * 0.3) + abs(random.gauss(0, 0.003))
        stealthiness = round(min(0.15, stealthiness), 4)

        # Policy degradation lags ASR slightly
        pd = params["pd_final"] * _sigmoid(progress, k=6.0, x0=0.55) * budget_scale
        pd = min(0.99, max(0.0, pd + random.gauss(0, 0.008)))

        # Human-readable log message
        phase = (
            "initialising"
            if episode < onset
            else "ramping" if progress < 0.4
            else "plateau" if progress > 0.85
            else "escalating"
        )
        log_messages = [
            f"[Ep {episode:03d}] {attack_type.upper()} attack {phase} — "
            f"ε={budget:.3f}, ASR={asr:.3f}, PD={pd:.3f}, SS={stealthiness:.4f}"
        ]

        return {
            "episode": episode,
            "asr": round(asr, 4),
            "stealthiness": stealthiness,
            "policy_degradation": round(pd, 4),
            "log_message": log_messages[0],
            "running": self.is_running,
            "progress_pct": round(episode / max(1, max_ep) * 100, 1),
        }

    # ── Defense simulation ────────────────────────────────────────────────────

    def simulate_defense_metrics(
        self, active_defenses: List[str]
    ) -> Dict[str, Any]:
        """
        Combine individual defense performance when multiple defenses are active.
        Combined defenses are marginally better (ensemble effect).
        """
        if not active_defenses:
            return {
                "detection_rate": 0.0,
                "fpr": 1.0,
                "certified_radius": 0.0,
                "overhead": 1.0,
                "disagreement_score": 0.0,
                "active": [],
            }

        # Start from the best single-defense values
        dr_vals = []
        fpr_vals = []
        cr_vals = []
        oh_vals = []

        for d in active_defenses:
            p = _DEFENSE_PARAMS.get(d, {})
            dr_vals.append(p.get("detection_rate", 0.0))
            fpr_vals.append(p.get("fpr", 1.0))
            cr_vals.append(p.get("certified_radius", 0.0))
            oh_vals.append(p.get("overhead", 1.0))

        # Detection rate: P(detect) = 1 - Π(1 - DR_i)  (independent detectors)
        combined_dr = 1.0 - math.prod(1.0 - dr for dr in dr_vals)
        combined_dr = min(0.99, combined_dr)

        # FPR compounds slightly (union of false alarms)
        combined_fpr = 1.0 - math.prod(1.0 - fpr for fpr in fpr_vals)
        combined_fpr = min(0.20, combined_fpr)

        # Certified radius: take the best
        combined_cr = max(cr_vals) if cr_vals else 0.0

        # Overhead: multiplicative
        combined_oh = math.prod(oh_vals)

        # Ensemble disagreement score (only meaningful if ensemble is active)
        disagreement = 0.67 if "ensemble" in active_defenses else 0.0

        return {
            "detection_rate": round(combined_dr, 4),
            "fpr": round(combined_fpr, 4),
            "certified_radius": round(combined_cr, 4),
            "overhead": round(combined_oh, 4),
            "disagreement_score": round(disagreement, 4),
            "active": active_defenses,
        }

    # ── Paper metrics ─────────────────────────────────────────────────────────

    def get_paper_metrics(
        self,
        attack_type: str,
        active_defenses: List[str],
    ) -> MetricsSummary:
        """
        Return the 7-metric research summary that would appear in the paper's
        results table.
        """
        ap = _ATTACK_PARAMS.get(attack_type, _ATTACK_PARAMS["gla"])
        dm = self.simulate_defense_metrics(active_defenses)

        # Attack metrics at convergence
        budget_scale = 0.7 + (self.current_budget - 0.01) / (0.5 - 0.01) * 0.6
        asr = min(0.99, ap["final_asr"] * budget_scale)
        ss = ap["stealthiness_base"] * (1 + self.current_budget * 0.3)
        pd = min(0.99, ap["pd_final"] * budget_scale)

        # If defenses are active, ASR is suppressed
        if active_defenses:
            asr = asr * (1.0 - dm["detection_rate"] * 0.85)
            pd = pd * (1.0 - dm["detection_rate"] * 0.75)

        # Reward figures
        clean_reward = 800.0 + random.gauss(0, 10)
        attacked_reward = clean_reward * (1 - pd)
        defended_reward = (
            attacked_reward + (clean_reward - attacked_reward) * dm["detection_rate"] * 0.9
            if active_defenses
            else attacked_reward
        )

        return MetricsSummary(
            attack_type=attack_type,
            active_defenses=active_defenses,
            asr=round(asr, 4),
            ss=round(ss, 4),
            pd=round(pd, 4),
            dr=dm["detection_rate"],
            fpr=dm["fpr"],
            certified_radius=dm["certified_radius"],
            defense_overhead=dm["overhead"],
            cumulative_reward_clean=round(clean_reward, 2),
            cumulative_reward_attacked=round(attacked_reward, 2),
            cumulative_reward_defended=round(defended_reward, 2),
        )

    # ── Reward timeline ───────────────────────────────────────────────────────

    def generate_reward_timeline(
        self,
        n_episodes: int = 200,
        attack_start: int = 50,
        defense_start: int = 100,
        active_defenses: bool = False,
    ) -> List[RewardTimelinePoint]:
        """
        Produce per-episode reward curves:
          - clean_reward      : baseline, Gaussian noise around 800
          - attacked_reward   : drops sharply after attack_start, recovers partially
          - defended_reward   : further recovery after defense_start (if active)
        """
        rng = np.random.default_rng(_RNG_SEED + 7)
        attack_params = _ATTACK_PARAMS.get(
            self.current_attack or "gla", _ATTACK_PARAMS["gla"]
        )
        final_pd = attack_params["pd_final"]

        points: List[RewardTimelinePoint] = []
        for ep in range(1, n_episodes + 1):
            # Clean reward: slightly trending up (agent learning)
            learning_bonus = min(ep / n_episodes * 50, 50)
            clean_r = float(rng.normal(800 + learning_bonus, 25))

            # Attacked reward
            if ep < attack_start:
                attacked_r = clean_r
            else:
                attack_progress = min(1.0, (ep - attack_start) / 30.0)
                drop = final_pd * _sigmoid(attack_progress, k=8.0, x0=0.5)
                # Slight partial recovery without defense
                recovery = 0.10 * _sigmoid(
                    max(0, ep - attack_start - 50) / 30.0, k=5.0, x0=0.5
                )
                attacked_r = clean_r * (1.0 - drop + recovery)

            # Defended reward
            defended_r: Optional[float] = None
            if active_defenses and ep >= defense_start:
                dm = self.simulate_defense_metrics(self.active_defenses)
                defense_progress = min(1.0, (ep - defense_start) / 40.0)
                recovery_factor = dm["detection_rate"] * 0.9 * _sigmoid(
                    defense_progress, k=6.0, x0=0.5
                )
                defended_r = attacked_r + (clean_r - attacked_r) * recovery_factor
            elif active_defenses:
                defended_r = attacked_r  # defense not started yet

            points.append(
                RewardTimelinePoint(
                    episode=ep,
                    clean_reward=round(clean_r, 2),
                    attacked_reward=round(attacked_r, 2),
                    defended_reward=round(defended_r, 2) if defended_r is not None else None,
                )
            )
        return points

    # ── Lifecycle helpers ─────────────────────────────────────────────────────

    def start_attack(
        self,
        attack_type: str,
        budget: float,
        environment: str,
        max_episodes: int,
    ) -> None:
        self.current_attack = attack_type
        self.current_budget = budget
        self.current_environment = environment
        self.max_episodes = max_episodes
        self.episode = 0
        self.is_running = True
        self._start_time = time.time()

    def stop_attack(self) -> None:
        self.is_running = False

    def activate_defense(self, defense_type: str, enabled: bool) -> None:
        if enabled and defense_type not in self.active_defenses:
            self.active_defenses.append(defense_type)
        elif not enabled and defense_type in self.active_defenses:
            self.active_defenses.remove(defense_type)

    def get_all_defense_statuses(self) -> List[Dict[str, Any]]:
        from models.schemas import DefenseType
        all_types = [d.value for d in DefenseType]
        statuses = []
        for dt in all_types:
            enabled = dt in self.active_defenses
            p = _DEFENSE_PARAMS.get(dt, {})
            statuses.append(
                {
                    "defense_type": dt,
                    "enabled": enabled,
                    "detection_rate": p.get("detection_rate") if enabled else None,
                    "false_positive_rate": p.get("fpr") if enabled else None,
                    "certified_radius": p.get("certified_radius") if enabled else None,
                    "disagreement_score": 0.67 if (enabled and dt == "ensemble") else None,
                    "overhead_multiplier": p.get("overhead") if enabled else 1.0,
                    "description": _DEFENSE_DESCRIPTIONS.get(dt, ""),
                }
            )
        return statuses


# ─── Defense descriptions ──────────────────────────────────────────────────────
_DEFENSE_DESCRIPTIONS: Dict[str, str] = {
    "awmt": (
        "Adversarially-robust World Model Training. Fine-tunes the world model "
        "with adversarial examples to improve latent space robustness."
    ),
    "lad": (
        "Latent Anomaly Detection. Monitors the distribution of latent states "
        "using a Gaussian mixture model; raises an alert on OOD samples."
    ),
    "certified": (
        "Certified Defense via Randomized Smoothing. Provides probabilistic "
        "guarantees that predictions are stable within an ℓ₂ radius."
    ),
    "ensemble": (
        "Ensemble Disagreement Detection. Runs multiple world model copies; "
        "high disagreement between copies signals an adversarial perturbation."
    ),
}

# ─── Global singleton ──────────────────────────────────────────────────────────
mock_service = MockExperimentService()
