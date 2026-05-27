@echo off
echo Installing Python dependencies for DreamerV3 CPU implementation...

:: Install PyTorch for CPU explicitly
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

:: Install Reinforcement Learning environments
pip install gymnasium minigrid

:: Install Flow models for LAD defense
pip install nflows

:: Install FastAPI stack for backend
pip install fastapi uvicorn

:: Install Data Science and ML utilities
pip install scikit-learn numpy matplotlib

echo Dependencies installed successfully.
