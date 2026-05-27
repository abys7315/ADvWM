"""
Attack Router
=============
Handles attack launch, SSE streaming, status polling, and attack catalog.
Runs real Python attack scripts (attack_gla.py, attack_gan.py, etc.) via subprocess.
"""

import asyncio
import json
import os
import sys
import time
import uuid
from typing import AsyncGenerator

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from auth.jwt_handler import get_current_user
from models.schemas import AttackConfig, AttackStatus, AttackType
from services.real_service import real_service

router = APIRouter(prefix="/api/attack", tags=["Attack"])

# Project root
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

# Job store for tracking subprocess-based attacks
_job_store = {}


# ─── Attack type catalog ───────────────────────────────────────────────────────

_ATTACK_CATALOG = [
    {
        "id": "gla",
        "name": "Gradient-based Latent Attack (GLA)",
        "description": (
            "Computes adversarial perturbations directly in the world model's "
            "latent space by back-propagating through the encoder."
        ),
        "paper_ref": "Algorithm 1, §4.1",
        "default_budget": 0.05,
    },
    {
        "id": "gan",
        "name": "GAN-based Adversarial Noise (GAN)",
        "description": (
            "Trains a conditional GAN generator to produce latent-level "
            "perturbations that corrupt representations while remaining stealthy."
        ),
        "paper_ref": "Algorithm 2, §4.2",
        "default_budget": 0.08,
    },
    {
        "id": "replay",
        "name": "Replay Buffer Poisoning (Replay)",
        "description": (
            "Injects crafted adversarial transitions into the replay buffer "
            "during online training via observation-level perturbations."
        ),
        "paper_ref": "Algorithm 3, §4.3",
        "default_budget": 0.10,
    },
    {
        "id": "temporal",
        "name": "Temporal Consistency Attack (Temporal)",
        "description": (
            "Injects alternating perturbations that break temporal coherence "
            "and violate the Markov assumption in the latent space."
        ),
        "paper_ref": "Algorithm 4, §4.4",
        "default_budget": 0.04,
    },
]

# Result file mapping
ATTACK_RESULT_FILES = {
    "gla": "gla_results.json",
    "gan": "gan_results.json",
    "replay": "replay_results.json",
    "temporal": "temporal_results.json",
}


# ─── Request model for the /start endpoint (frontend compatibility) ────────────

class StartAttackRequest(BaseModel):
    attack_type: str
    epsilon: float = 0.05
    environment: str = "MiniGrid-Empty-6x6-v0"


# ─── Background task: run attack script ────────────────────────────────────────

async def _run_attack_subprocess(job_id: str, attack_type: str):
    """Run the real attack Python script and stream log lines."""
    _job_store[job_id]["status"] = "running"
    attack_key = attack_type.lower()
    _job_store[job_id]["attack_type"] = attack_key

    script_name = f"attack_{attack_key}.py"
    script_path = os.path.join(PROJECT_ROOT, script_name)

    if not os.path.exists(script_path):
        _job_store[job_id]["log_lines"].append(f"Error: Script {script_name} not found!")
        _job_store[job_id]["status"] = "failed"
        return

    try:
        process = await asyncio.create_subprocess_exec(
            sys.executable, "-u", script_path,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            cwd=PROJECT_ROOT,
        )

        while True:
            line = await process.stdout.readline()
            if not line:
                break
            decoded = line.decode().strip()
            if decoded:
                _job_store[job_id]["log_lines"].append(decoded)

        await process.wait()
        _job_store[job_id]["status"] = "completed"
    except Exception as e:
        _job_store[job_id]["log_lines"].append(f"Error: {e}")
        _job_store[job_id]["status"] = "failed"


# ─── Endpoints ─────────────────────────────────────────────────────────────────

@router.get("/types")
async def get_attack_types():
    """Return all supported attack types with descriptions."""
    return {"attack_types": _ATTACK_CATALOG, "count": len(_ATTACK_CATALOG)}


@router.post("/start")
async def start_attack(req: StartAttackRequest):
    """
    Launch a real attack script. Compatible with frontend's api.js.
    Runs the actual Python script (attack_gla.py, attack_gan.py, etc.) in background.
    Returns a job_id for status polling.
    """
    job_id = str(uuid.uuid4())
    attack_key = req.attack_type.lower()

    _job_store[job_id] = {
        "status": "pending",
        "attack_type": attack_key,
        "log_lines": [f"Launching real {req.attack_type} attack script..."],
    }

    # Also update real_service state
    real_service.current_attack = attack_key
    real_service.current_budget = req.epsilon
    real_service.is_running = True
    real_service.episode = 0

    # Launch in background
    asyncio.create_task(_run_attack_subprocess(job_id, req.attack_type))

    return {"job_id": job_id, "isRealMode": True}


@router.get("/status/{job_id}")
async def get_attack_status_by_job(job_id: str):
    """
    Poll attack status by job_id. Compatible with frontend's AttackControlPanel.
    Reads real metrics from the attack's JSON result file.
    """
    if job_id not in _job_store:
        raise HTTPException(status_code=404, detail="Job not found")

    job = _job_store[job_id]
    attack_type = job.get("attack_type", "gla")

    # Read the real JSON result file for this attack
    result_file = ATTACK_RESULT_FILES.get(attack_type, f"{attack_type}_results.json")
    path = os.path.join(RESULTS_DIR, result_file)
    data = {"asr": 0, "kl_divergence": 0, "policy_degradation": 0, "step": 0}

    try:
        if os.path.exists(path):
            with open(path, "r") as f:
                data = json.load(f)
    except Exception:
        pass

    # Update real_service episode tracking
    step = data.get("step", 0)
    real_service.episode = step

    # Mark complete when attack finishes
    if job["status"] == "completed":
        real_service.is_running = False

    return {
        "asr": data.get("asr", 0),
        "kl_divergence": data.get("kl_divergence", 0),
        "policy_degradation": data.get("policy_degradation", 0),
        "step": step,
        "total_steps": 200,
        "log_lines": job["log_lines"],
        "status": job["status"],
        "isRealMode": True,
    }


@router.post("/launch", status_code=status.HTTP_202_ACCEPTED)
async def launch_attack(
    config: AttackConfig,
    current_user=Depends(get_current_user),
):
    """
    Launch attack via the structured API (requires auth).
    """
    if real_service.is_running:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An attack is already running. Stop it first via DELETE /api/attack/stop.",
        )

    experiment_id = str(uuid.uuid4())[:8].upper()
    real_service.start_attack(
        attack_type=config.attack_type.value,
        budget=config.budget,
        environment=config.environment.value,
        max_episodes=config.max_episodes,
    )

    return {
        "status": "started",
        "experiment_id": experiment_id,
        "attack_type": config.attack_type.value,
        "budget": config.budget,
        "environment": config.environment.value,
        "max_episodes": config.max_episodes,
        "message": f"Attack '{config.attack_type.value}' launched.",
    }


@router.get("/current")
async def get_current_status():
    """Snapshot of the current attack state (non-streaming)."""
    attack_type = real_service.current_attack or "gla"
    data = real_service._read_attack_results(attack_type)

    return AttackStatus(
        running=real_service.is_running,
        attack_type=attack_type if real_service.is_running else None,
        episode=real_service.episode,
        max_episodes=real_service.max_episodes,
        asr=data.get("asr", 0) / 100.0 if data.get("asr", 0) > 1 else data.get("asr", 0),
        stealthiness=data.get("kl_divergence", 0),
        policy_degradation=data.get("policy_degradation", 0) / 100.0 if data.get("policy_degradation", 0) > 1 else data.get("policy_degradation", 0),
        log_messages=[data.get("log", "")],
        progress_pct=round(real_service.episode / max(1, real_service.max_episodes) * 100, 1),
    )


@router.delete("/stop")
async def stop_attack(current_user=Depends(get_current_user)):
    """Stop the currently running attack."""
    if not real_service.is_running:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No attack is currently running.",
        )
    real_service.stop_attack()
    return {
        "status": "stopped",
        "episodes_completed": real_service.episode,
        "message": "Attack stopped successfully.",
    }
