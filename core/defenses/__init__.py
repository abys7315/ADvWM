"""Defense modules package init."""
from .awmt import AWMT, AWMTConfig
from .lad import LAD, LADConfig, RealNVP
from .certified_defense import CertifiedDefense, CertifiedDefenseConfig
from .ensemble_defense import EnsembleWorldModel, EnsembleConfig

__all__ = [
    "AWMT", "AWMTConfig",
    "LAD", "LADConfig", "RealNVP",
    "CertifiedDefense", "CertifiedDefenseConfig",
    "EnsembleWorldModel", "EnsembleConfig",
]

DEFENSE_REGISTRY = {
    "awmt":      AWMT,
    "lad":       LAD,
    "certified": CertifiedDefense,
    "ensemble":  EnsembleWorldModel,
}
