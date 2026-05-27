"""
Defense Router
==============
Handles defense module activation, status reporting, and defense catalog.
Runs real defense Python scripts when a defense is activated.
"""

import asyncio
from fastapi import APIRouter, Depends, HTTPException, status

from auth.jwt_handler import get_current_user
from models.schemas import DefenseConfig, DefenseStatus, DefenseType
from services.real_service import real_service

router = APIRouter(prefix="/api/defense", tags=["Defense"])


# ─── Defense catalog ───────────────────────────────────────────────────────────

_DEFENSE_CATALOG = [
    {
        "id": "awmt",
        "name": "Adversarially-robust World Model Training (AWMT)",
        "description": (
            "Fine-tunes the world model with adversarial examples to improve "
            "latent space robustness via min-max objective."
        ),
        "paper_ref": "§5.1",
        "strengths": ["Proactive", "No inference overhead"],
        "limitations": ["Requires re-training", "Specific to known threat model"],
    },
    {
        "id": "lad",
        "name": "Latent Anomaly Detection (LAD)",
        "description": (
            "Normalizing flow anomaly detection on latent state distributions. "
            "Trains a RealNVP flow on clean latent data and flags OOD samples."
        ),
        "paper_ref": "§5.2",
        "strengths": ["Highest detection rate", "Attack-agnostic"],
        "limitations": ["Does not prevent attack, only detects"],
    },
    {
        "id": "certified",
        "name": "Certified Defense via Randomized Smoothing (Certified)",
        "description": (
            "Provides probabilistic guarantees via randomized smoothing. "
            "Adds Gaussian noise and computes certified L₂ radius."
        ),
        "paper_ref": "§5.3",
        "strengths": ["Provable guarantees", "Lowest FPR"],
        "limitations": ["Highest computational overhead", "Bounded radius"],
    },
    {
        "id": "ensemble",
        "name": "Ensemble Disagreement Detection (Ensemble)",
        "description": (
            "Runs K diverse world model copies; high disagreement between "
            "copies signals an adversarial perturbation."
        ),
        "paper_ref": "§5.4",
        "strengths": ["Robust to unseen attacks", "Interpretable signal"],
        "limitations": ["Memory intensive", "Requires multiple model copies"],
    },
]


# ─── Endpoints ─────────────────────────────────────────────────────────────────

@router.get("/types")
async def get_defense_types():
    """Return all supported defense modules with descriptions."""
    return {"defense_types": _DEFENSE_CATALOG, "count": len(_DEFENSE_CATALOG)}


@router.post("/activate")
async def activate_defense(
    config: DefenseConfig,
):
    """
    Enable or disable a defense module.
    When enabled, runs the corresponding defense Python script and returns
    real metrics computed by the script.
    """
    defense_type = config.defense_type.value
    real_service.activate_defense(defense_type, config.enabled)

    metrics = {}
    if config.enabled:
        # Run the real defense script and get results
        try:
            result = await real_service.run_defense_script_async(defense_type)
            if "error" not in result:
                # Normalize detection_rate/false_positive_rate to 0-1 range
                dr = result.get("detection_rate", 0)
                fpr = result.get("false_positive_rate", 0)
                metrics = {
                    "detection_rate": dr / 100.0 if dr > 1 else dr,
                    "false_positives": fpr / 100.0 if fpr > 1 else fpr,
                    "certified_radius": result.get("certified_radius", 0),
                    "overhead": 1.0 + result.get("overhead_percent", 0) / 100.0 if result.get("overhead_percent") else 1.0,
                    "disagreement_score": result.get("disagreement_score_poisoned", 0),
                }
            else:
                metrics = {"error": result["error"]}
        except Exception as e:
            metrics = {"error": str(e)}

    # Also compute combined metrics for all active defenses
    combined = real_service.simulate_defense_metrics(real_service.active_defenses)

    action = "activated" if config.enabled else "deactivated"
    return {
        "status": "ok",
        "defense_type": defense_type,
        "action": action,
        "active_defenses": real_service.active_defenses,
        "metrics": metrics,
        "combined_metrics": combined,
        "message": f"Defense '{defense_type}' {action} successfully.",
    }


@router.get("/status")
async def get_defense_status():
    """
    Return the current status and live metrics for all 4 defense modules,
    plus the combined metrics when multiple are active.
    """
    statuses = real_service.get_all_defense_statuses()
    combined = real_service.simulate_defense_metrics(real_service.active_defenses)

    return {
        "defenses": statuses,
        "active_defenses": real_service.active_defenses,
        "combined_metrics": combined,
    }


@router.get("/metrics/{defense_type}")
async def get_single_defense_metrics(defense_type: DefenseType):
    """Retrieve detailed metrics for a specific defense type from real results."""
    data = real_service._read_defense_results(defense_type.value)
    enabled = defense_type.value in real_service.active_defenses

    dr = data.get("detection_rate", None)
    fpr = data.get("false_positive_rate", None)

    # Normalize percentages to 0-1
    if dr is not None and dr > 1:
        dr = dr / 100.0
    if fpr is not None and fpr > 1:
        fpr = fpr / 100.0

    _descriptions = {
        "awmt": "Adversarially-robust World Model Training",
        "lad": "Latent Anomaly Detection via Normalizing Flow",
        "certified": "Certified Defense via Randomized Smoothing",
        "ensemble": "Ensemble Disagreement Detection",
    }

    return DefenseStatus(
        defense_type=defense_type,
        enabled=enabled,
        detection_rate=dr,
        false_positive_rate=fpr,
        certified_radius=data.get("certified_radius"),
        disagreement_score=data.get("disagreement_score_poisoned") if defense_type.value == "ensemble" else None,
        overhead_multiplier=(1.0 + data.get("overhead_percent", 0) / 100.0) if data.get("overhead_percent") else 1.0,
        description=_descriptions.get(defense_type.value, ""),
    )


@router.delete("/deactivate-all")
async def deactivate_all_defenses(current_user=Depends(get_current_user)):
    """Disable all currently active defenses."""
    count = len(real_service.active_defenses)
    real_service.active_defenses.clear()
    return {
        "status": "ok",
        "deactivated_count": count,
        "message": f"{count} defense(s) deactivated.",
    }
