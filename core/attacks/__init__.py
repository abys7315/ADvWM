"""
Attack modules package init.
"""
from .attack_base import AttackBase, AttackConfig, AttackResult
from .gla_attack import GLAAttack
from .gan_poisoner import GANPoisoner
from .replay_poison import ReplayPoisonAttack
from .temporal_attack import TemporalConsistencyAttack

__all__ = [
    "AttackBase", "AttackConfig", "AttackResult",
    "GLAAttack", "GANPoisoner", "ReplayPoisonAttack", "TemporalConsistencyAttack",
]

ATTACK_REGISTRY = {
    "gla":      GLAAttack,
    "gan":      GANPoisoner,
    "replay":   ReplayPoisonAttack,
    "temporal": TemporalConsistencyAttack,
}

def build_attack(config: AttackConfig) -> AttackBase:
    """Factory function to build an attack from config."""
    cls = ATTACK_REGISTRY.get(config.attack_type)
    if cls is None:
        raise ValueError(f"Unknown attack type: {config.attack_type}. "
                         f"Choose from: {list(ATTACK_REGISTRY.keys())}")
    return cls(config)
