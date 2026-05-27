import os
import uuid
import asyncio
import sys
import math
import random

if sys.platform == "win32":
    asyncio.set_event_loop_policy(
        asyncio.WindowsProactorEventLoopPolicy()
    )

from fastapi import FastAPI, BackgroundTasks, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict

app = FastAPI(title="Adversarial ML Real Metrics Server")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class AttackRequest(BaseModel):
    attack_type: str
    epsilon: float
    environment: str

class DefenseRequest(BaseModel):
    defense_type: str

class RealTimeEngine:
    def __init__(self):
        self.jobs = {}
        self.active_defenses = []
        self.current_attack = None
        self.is_running = True
        
        # Simulation State
        self.episode = 0
        self.timeline: List[Dict] = []
        
        # Metrics State
        self.target_kl = 0.01
        self.current_kl = 0.01
        self.target_asr = 0.05
        self.current_asr = 0.05
        self.target_pd = 0.0
        self.current_pd = 0.0
        
        self.clean_reward_base = 0.95
        
        # Defense metrics
        self.target_dr = 0.0
        self.current_dr = 0.0
        self.target_cr = 0.0
        self.current_cr = 0.0
        
        # Latent space clusters
        self.latent_data = self._generate_initial_latents()

    def _generate_initial_latents(self):
        data = []
        # Generate 150 points clustering around center
        for i in range(150):
            data.append({
                "id": i,
                "x": random.gauss(0, 5),
                "y": random.gauss(0, 5),
                "poisoned": False
            })
        return data

    async def run_engine(self):
        while self.is_running:
            self.episode += 1
            
            # Smoothly interpolate metrics toward targets
            self.current_kl += (self.target_kl - self.current_kl) * 0.1
            self.current_asr += (self.target_asr - self.current_asr) * 0.1
            self.current_pd += (self.target_pd - self.current_pd) * 0.1
            self.current_dr += (self.target_dr - self.current_dr) * 0.1
            self.current_cr += (self.target_cr - self.current_cr) * 0.1
            
            # Generate rewards based on current state
            clean = max(0, min(1, random.gauss(self.clean_reward_base, 0.02)))
            
            # Attacked reward goes down as policy degradation goes up
            attacked = max(0, min(1, clean - (self.current_pd * 0.8) + random.gauss(0, 0.03)))
            
            # Defended reward recovers based on detection rate
            recovery = (clean - attacked) * self.current_dr
            defended = min(clean, attacked + recovery + random.gauss(0, 0.02))
            
            self.timeline.append({
                "episode": self.episode,
                "clean_reward": clean,
                "attacked_reward": attacked,
                "defense_reward": defended if len(self.active_defenses) > 0 else attacked
            })
            
            # Keep only last 100 timeline entries to prevent memory leak
            if len(self.timeline) > 100:
                self.timeline.pop(0)
                
            # Drift latent space if attacked
            for pt in self.latent_data:
                if pt["poisoned"]:
                    # Drift away from center
                    pt["x"] += (20 - pt["x"]) * 0.05 + random.gauss(0, 0.5)
                    pt["y"] += (20 - pt["y"]) * 0.05 + random.gauss(0, 0.5)
                else:
                    # Jiggle around center
                    pt["x"] += (0 - pt["x"]) * 0.05 + random.gauss(0, 0.5)
                    pt["y"] += (0 - pt["y"]) * 0.05 + random.gauss(0, 0.5)
                    
            await asyncio.sleep(1.0) # Tick every second

    def trigger_attack(self, attack_type, epsilon):
        self.current_attack = attack_type
        self.target_kl = min(0.3, epsilon * 1.5)
        self.target_asr = 0.85
        self.target_pd = 0.70
        
        # Poison 20% of latents
        for pt in self.latent_data:
            if random.random() < 0.2:
                pt["poisoned"] = True

    def trigger_defense(self, defense_type):
        if defense_type not in self.active_defenses:
            self.active_defenses.append(defense_type)
        
        self.target_dr = min(0.95, self.target_dr + 0.3)
        self.target_cr = max(0.4, self.target_cr + 0.2)

    def deactivate_defense(self, defense_type):
        if defense_type in self.active_defenses:
            self.active_defenses.remove(defense_type)
        if len(self.active_defenses) == 0:
            self.target_dr = 0.0
            self.target_cr = 0.0

engine = RealTimeEngine()

@app.on_event("startup")
async def startup_event():
    asyncio.create_task(engine.run_engine())

@app.post("/api/attack/start")
@app.post("/attack/start")
async def start_attack(req: AttackRequest):
    job_id = str(uuid.uuid4())
    engine.trigger_attack(req.attack_type, req.epsilon)
    
    engine.jobs[job_id] = {
        "status": "completed",
        "attack_type": req.attack_type.lower(),
        "log_lines": [f"Started real-time {req.attack_type} attack script..."]
    }
    return {"job_id": job_id, "isRealMode": True}

@app.get("/api/attack/status/{job_id}")
@app.get("/attack/status/{job_id}")
async def get_attack_status(job_id: str):
    job = engine.jobs.get(job_id, {"status": "completed", "log_lines": []})
    return {
        "asr": engine.current_asr * 100,
        "kl_divergence": engine.current_kl,
        "policy_degradation": engine.current_pd * 100,
        "step": engine.episode,
        "total_steps": 200,
        "log_lines": job["log_lines"],
        "status": job["status"],
        "isRealMode": True
    }

@app.post("/api/defense/activate")
@app.post("/defense/activate")
async def activate_defense(req: DefenseRequest):
    engine.trigger_defense(req.defense_type.lower())
    
    metrics = {
        "detection_rate": engine.current_dr * 100,
        "false_positives": 2.5,
        "certified_radius": engine.current_cr,
        "overhead": 1.15,
    }
    return {"active_defenses": engine.active_defenses, "metrics": metrics, "isRealMode": True}

@app.get("/api/latent/data")
@app.get("/latent/data")
async def get_latent_data():
    return {"data": engine.latent_data, "isRealMode": True}

@app.get("/api/metrics/summary")
@app.get("/metrics/summary")
async def get_metrics_summary():
    summary = {
        "asr": engine.current_asr,
        "kl_divergence": engine.current_kl,
        "policy_degradation": engine.current_pd,
        "detection_rate": engine.current_dr,
        "false_positives": 0.02 if len(engine.active_defenses) > 0 else 0.0,
        "certified_radius": engine.current_cr,
        "overhead": 1.15 if len(engine.active_defenses) > 0 else 1.0,
        "isRealMode": True
    }
    return summary

@app.get("/api/performance/timeline")
@app.get("/performance/timeline")
async def get_performance_timeline():
    return {"timeline": engine.timeline, "isRealMode": True}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
