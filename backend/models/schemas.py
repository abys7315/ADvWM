from enum import Enum
from typing import List, Optional, Any, Dict
from pydantic import BaseModel, Field


# ─── Enums ─────────────────────────────────────────────────────────────────────

class AttackType(str, Enum):
    gla = "gla"           # Gradient-based Latent Attack
    gan = "gan"           # GAN-based Adversarial Noise
    replay = "replay"     # Replay Buffer Poisoning
    temporal = "temporal" # Temporal Consistency Attack


class EnvironmentType(str, Enum):
    carla = "carla"
    minigrid = "minigrid"
    atari = "atari"
    mujoco = "mujoco"


class DefenseType(str, Enum):
    awmt = "awmt"           # Adversarially-robust World Model Training
    lad = "lad"             # Latent Anomaly Detection
    certified = "certified" # Certified Defense via Randomized Smoothing
    ensemble = "ensemble"   # Ensemble Disagreement Detection


# ─── Request Schemas ───────────────────────────────────────────────────────────

class AttackConfig(BaseModel):
    attack_type: AttackType = AttackType.gla
    budget: float = Field(default=0.05, ge=0.01, le=0.5, description="Perturbation budget ε")
    environment: EnvironmentType = EnvironmentType.carla
    max_episodes: int = Field(default=100, ge=1, le=1000)
    target_layer: Optional[str] = Field(default="latent_z", description="Target layer in world model")
    stealth_mode: bool = Field(default=True, description="Minimize detection footprint")


class DefenseConfig(BaseModel):
    defense_type: DefenseType
    enabled: bool = True
    threshold: Optional[float] = Field(default=None, description="Detection threshold override")
    parameters: Optional[Dict[str, Any]] = Field(default=None)


class ExperimentConfig(BaseModel):
    attack_config: AttackConfig
    defense_configs: List[DefenseConfig] = Field(default_factory=list)
    num_episodes: int = Field(default=200, ge=1, le=2000)
    seed: int = Field(default=42)
    description: Optional[str] = None
    save_trajectories: bool = True


# ─── Response Schemas ──────────────────────────────────────────────────────────

class AttackStatus(BaseModel):
    running: bool
    experiment_id: Optional[str] = None
    attack_type: Optional[AttackType] = None
    episode: int = 0
    max_episodes: int = 100
    asr: float = 0.0                     # Attack Success Rate
    stealthiness: float = 0.0            # Perturbation stealthiness (lower = stealthier)
    policy_degradation: float = 0.0      # Drop in cumulative reward
    log_messages: List[str] = Field(default_factory=list)
    elapsed_seconds: float = 0.0
    progress_pct: float = 0.0


class MetricsSummary(BaseModel):
    attack_type: str = "gla"
    active_defenses: List[str] = Field(default_factory=list)
    # Attack metrics
    asr: float = Field(description="Attack Success Rate")
    ss: float = Field(description="Stealthiness Score")
    pd: float = Field(description="Policy Degradation")
    # Defense metrics
    dr: float = Field(description="Detection Rate")
    fpr: float = Field(description="False Positive Rate")
    certified_radius: float = Field(description="Certified Robustness Radius")
    defense_overhead: float = Field(description="Runtime overhead multiplier")
    # Additional
    cumulative_reward_clean: float = 800.0
    cumulative_reward_attacked: float = 200.0
    cumulative_reward_defended: float = 600.0


class LatentPoint(BaseModel):
    x: float
    y: float
    poisoned: bool
    timestep: int
    reward: float
    latent_norm: float


class LatentTrajectory(BaseModel):
    points: List[LatentPoint]
    n_clean: int
    n_poisoned: int
    attack_type: Optional[str] = None
    environment: Optional[str] = None


class RewardTimelinePoint(BaseModel):
    episode: int
    clean_reward: float
    attacked_reward: float
    defended_reward: Optional[float] = None


class ExperimentResult(BaseModel):
    experiment_id: str
    status: str  # queued | running | completed | failed
    config: Optional[ExperimentConfig] = None
    metrics: Optional[MetricsSummary] = None
    latent_trajectory: Optional[LatentTrajectory] = None
    reward_timeline: Optional[List[RewardTimelinePoint]] = None
    created_at: str
    completed_at: Optional[str] = None
    estimated_time: Optional[str] = None


class DefenseStatus(BaseModel):
    defense_type: DefenseType
    enabled: bool
    detection_rate: Optional[float] = None
    false_positive_rate: Optional[float] = None
    certified_radius: Optional[float] = None
    disagreement_score: Optional[float] = None
    overhead_multiplier: Optional[float] = None
    description: str
