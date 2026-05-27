@echo off
mkdir checkpoints 2>nul
mkdir results 2>nul

echo [1/5] Training world model...
python train_dreamer.py
if %errorlevel% neq 0 (
    echo TRAINING FAILED. Stopping.
    pause
    exit /b 1
)

echo [2/5] Running GLA attack...
python attack_gla.py
if %errorlevel% neq 0 (
    echo ATTACK FAILED. Stopping.
    pause
    exit /b 1
)

echo [3/5] Training LAD defense...
python defense_lad.py

echo [4/4] Starting metrics server...
python -m uvicorn metrics_server:app --host 0.0.0.0 --port 8000
