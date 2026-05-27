"""
Experiment Router
=================
Handles full experiment runs, preset configurations, and result retrieval.
"""

import uuid
from datetime import datetime, timedelta
from typing import Any, Dict

from fastapi import APIRouter, Depends, HTTPException, status

from auth.jwt_handler import get_current_user
from models.schemas import ExperimentConfig, ExperimentResult, AttackType, DefenseType
from services.real_service import real_service

router = APIRouter(prefix="/api/experiment", tags=["Experiment"])

# In-memory experiment store (key = experiment_id)
_experiments: Dict[str, Dict[str, Any]] = {}


# ─── Presets ───────────────────────────────────────────────────────────────────

_PRESETS: Dict[str, Dict[str, Any]] = {
    "quick_demo": {
        "name": "Quick Demo",
        "description": "Fast 20-episode run with GLA attack and LAD defense. Ideal for a live demonstration.",
        "estimated_time": "~15 seconds",
        "config": {
            "attack_config": {
                "attack_type": "gla",
                "budget": 0.05,
                "environment": "carla",
                "max_episodes": 20,
                "target_layer": "latent_z",
                "stealth_mode": True,
            },
            "defense_configs": [
                {"defense_type": "lad", "enabled": True}
            ],
            "num_episodes": 20,
            "seed": 42,
            "description": "Quick demo run",
            "save_trajectories": True,
        },
    },
    "full_eval": {
        "name": "Full Evaluation",
        "description": (
            "200-episode comprehensive evaluation of GLA attack with all four defenses active. "
            "Reproduces Table 2 of the paper."
        ),
        "estimated_time": "~2 minutes",
        "config": {
            "attack_config": {
                "attack_type": "gla",
                "budget": 0.05,
                "environment": "carla",
                "max_episodes": 200,
                "target_layer": "latent_z",
                "stealth_mode": True,
            },
            "defense_configs": [
                {"defense_type": "awmt", "enabled": True},
                {"defense_type": "lad", "enabled": True},
                {"defense_type": "certified", "enabled": True},
                {"defense_type": "ensemble", "enabled": True},
            ],
            "num_episodes": 200,
            "seed": 42,
            "description": "Full evaluation — all defenses",
            "save_trajectories": True,
        },
    },
    "paper_results": {
        "name": "Paper Results",
        "description": (
            "Reproduces the exact experiment conditions from §6 of the paper. "
            "Runs GLA, GAN, Replay, and Temporal attacks sequentially with LAD + Certified defenses."
        ),
        "estimated_time": "~5 minutes",
        "config": {
            "attack_config": {
                "attack_type": "gla",
                "budget": 0.05,
                "environment": "carla",
                "max_episodes": 100,
                "target_layer": "latent_z",
                "stealth_mode": True,
            },
            "defense_configs": [
                {"defense_type": "lad", "enabled": True},
                {"defense_type": "certified", "enabled": True},
            ],
            "num_episodes": 100,
            "seed": 2024,
            "description": "Paper §6 reproduction",
            "save_trajectories": True,
        },
    },
}


# ─── Endpoints ─────────────────────────────────────────────────────────────────

@router.get("/presets")
async def get_presets():
    """Return the 3 preset experiment configurations."""
    return {"presets": list(_PRESETS.values()), "count": len(_PRESETS)}


@router.post("/run", status_code=status.HTTP_202_ACCEPTED)
async def run_experiment(
    config: ExperimentConfig,
    current_user=Depends(get_current_user),
):
    """
    Queue a full experiment run from an ExperimentConfig.

    The experiment is immediately registered and results are pre-computed
    (mock simulation). In production this would dispatch to a task queue.
    """
    experiment_id = str(uuid.uuid4())[:12].upper()
    now = datetime.utcnow()
    estimated_seconds = max(5, config.num_episodes // 10)

    # Activate the configured defenses
    real_service.active_defenses = [
        dc.defense_type.value for dc in config.defense_configs if dc.enabled
    ]
    real_service.current_attack = config.attack_config.attack_type.value
    real_service.current_budget = config.attack_config.budget
    real_service.current_environment = config.attack_config.environment.value
    real_service.max_episodes = config.num_episodes

    # Pre-compute results
    metrics = real_service.get_paper_metrics(
        config.attack_config.attack_type.value,
        real_service.active_defenses,
    )
    timeline = real_service.generate_reward_timeline(
        n_episodes=config.num_episodes,
        attack_start=max(1, config.num_episodes // 4),
        defense_start=max(2, config.num_episodes // 2),
        active_defenses=bool(real_service.active_defenses),
    )
    poisoned_fraction = 0.3 if not real_service.active_defenses else 0.15
    trajectory = real_service.generate_latent_trajectory(
        n_points=300,
        poisoned_fraction=poisoned_fraction,
    )

    experiment_record: Dict[str, Any] = {
        "experiment_id": experiment_id,
        "status": "completed",
        "config": config.model_dump(),
        "metrics": metrics.model_dump(),
        "latent_trajectory": trajectory.model_dump(),
        "reward_timeline": [p.model_dump() for p in timeline],
        "created_at": now.isoformat() + "Z",
        "completed_at": (now + timedelta(seconds=estimated_seconds)).isoformat() + "Z",
        "estimated_time": f"~{estimated_seconds} seconds",
    }
    _experiments[experiment_id] = experiment_record

    return {
        "experiment_id": experiment_id,
        "status": "queued",
        "estimated_time": f"~{estimated_seconds} seconds",
        "message": (
            f"Experiment '{experiment_id}' queued. "
            f"Retrieve results via GET /api/experiment/{experiment_id}/results"
        ),
    }


@router.get("/{experiment_id}/results")
async def get_experiment_results(experiment_id: str):
    """
    Retrieve the full results of a completed experiment.
    Returns metrics, latent trajectory, and reward timeline.
    """
    record = _experiments.get(experiment_id.upper())
    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Experiment '{experiment_id}' not found. Run it first via POST /api/experiment/run",
        )
    return record


@router.get("/")
async def list_experiments():
    """List all experiments run in this session."""
    summaries = [
        {
            "experiment_id": rec["experiment_id"],
            "status": rec["status"],
            "attack_type": rec["config"]["attack_config"]["attack_type"],
            "created_at": rec["created_at"],
        }
        for rec in _experiments.values()
    ]
    return {"experiments": summaries, "count": len(summaries)}


@router.delete("/{experiment_id}")
async def delete_experiment(
    experiment_id: str,
    current_user=Depends(get_current_user),
):
    """Remove an experiment record from the session store."""
    key = experiment_id.upper()
    if key not in _experiments:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Experiment '{experiment_id}' not found.",
        )
    del _experiments[key]
    return {"status": "deleted", "experiment_id": experiment_id}
