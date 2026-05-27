"""
Adversarial World Model Attacks on Autonomous Agents — Research API
===================================================================
FastAPI backend providing experiment management, attack simulation,
defense evaluation, and latent trajectory visualisation.

Run with:
    uvicorn main:app --reload --port 8000
"""

from contextlib import asynccontextmanager
from datetime import datetime

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# Routers
from auth.jwt_handler import router as auth_router
from routers.attack import router as attack_router
from routers.defense import router as defense_router
from routers.metrics import router as metrics_router
from routers.experiment import router as experiment_router

# Services
from services.real_service import real_service


# ─── Lifespan ──────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: pre-populate experiment store with demonstration data."""
    print("=" * 56)
    print("   Adversarial World Model -- Research API starting")
    print("=" * 56)

    print("[OK] API ready -- listening on http://localhost:8000")
    print("[OK] API ready -- listening on http://localhost:8000")
    print("[OK] Docs available at http://localhost:8000/docs")

    yield  # application runs here

    print("Shutting down Adversarial World Model API...")


# ─── Application ───────────────────────────────────────────────────────────────

app = FastAPI(
    title="Adversarial World Model Attacks on Autonomous Agents",
    description=(
        "Research API for the paper 'Adversarial World Model Attacks on Autonomous Agents'. "
        "Provides experiment management, attack simulation (GLA, GAN, Replay, Temporal), "
        "defense evaluation (AWMT, LAD, Certified, Ensemble), and latent trajectory visualisation."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)


# ─── CORS ──────────────────────────────────────────────────────────────────────

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",   # Create React App / Next.js
        "http://localhost:5173",   # Vite / SvelteKit
        "http://localhost:4173",   # Vite preview
        "http://127.0.0.1:3000",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Content-Type", "Authorization"],
)


# ─── Routers ───────────────────────────────────────────────────────────────────

app.include_router(auth_router)
app.include_router(attack_router)
app.include_router(defense_router)
app.include_router(metrics_router)
app.include_router(experiment_router)


# ─── Root endpoints ────────────────────────────────────────────────────────────

@app.get("/", tags=["Meta"])
async def root():
    """API information and available endpoint groups."""
    return {
        "name": "Adversarial World Model Attacks — Research API",
        "version": "1.0.0",
        "status": "operational",
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "endpoints": {
            "auth": {
                "login": "POST /api/auth/login",
                "me":    "GET  /api/auth/me",
            },
            "attack": {
                "types":  "GET    /api/attack/types",
                "launch": "POST   /api/attack/launch",
                "status": "GET    /api/attack/status  (SSE)",
                "current":"GET    /api/attack/current",
                "stop":   "DELETE /api/attack/stop",
            },
            "defense": {
                "types":    "GET    /api/defense/types",
                "activate": "POST   /api/defense/activate",
                "status":   "GET    /api/defense/status",
                "deactivate_all": "DELETE /api/defense/deactivate-all",
            },
            "metrics": {
                "summary":    "GET /api/metrics/summary",
                "timeline":   "GET /api/metrics/timeline",
                "comparison": "GET /api/metrics/comparison",
                "trajectory": "GET /api/latent/trajectory",
                "cluster_stats": "GET /api/latent/cluster-stats",
            },
            "experiment": {
                "presets": "GET    /api/experiment/presets",
                "run":     "POST   /api/experiment/run",
                "list":    "GET    /api/experiment/",
                "results": "GET    /api/experiment/{id}/results",
                "delete":  "DELETE /api/experiment/{id}",
            },
        },
        "docs": "http://localhost:8000/docs",
        "redoc": "http://localhost:8000/redoc",
        "demo_credentials": {
            "username": "researcher",
            "password": "worldmodel2024",
        },
    }


@app.get("/health", tags=["Meta"])
async def health_check():
    """Liveness probe."""
    return JSONResponse(
        status_code=200,
        content={
            "status": "healthy",
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "attack_running": real_service.is_running,
            "active_defenses": real_service.active_defenses,
            "current_attack": real_service.current_attack,
        },
    )


# ─── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
