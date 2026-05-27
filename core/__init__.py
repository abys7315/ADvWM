"""Core package init — Adversarial World Model Security."""
from .world_model import RSSM, Encoder, Decoder, RewardPredictor, DreamerAgent, ReplayBuffer
from .attacks import GLAAttack, GANPoisoner, ReplayPoisonAttack, TemporalConsistencyAttack, AttackConfig, build_attack
from .defenses import AWMT, LAD, CertifiedDefense, EnsembleWorldModel
from .evaluation import ExperimentRunner, ExperimentConfig, EvalResult

__version__ = "1.0.0"
__all__ = [
    "RSSM", "Encoder", "Decoder", "RewardPredictor", "DreamerAgent", "ReplayBuffer",
    "GLAAttack", "GANPoisoner", "ReplayPoisonAttack", "TemporalConsistencyAttack",
    "AttackConfig", "build_attack",
    "AWMT", "LAD", "CertifiedDefense", "EnsembleWorldModel",
    "ExperimentRunner", "ExperimentConfig", "EvalResult",
]
