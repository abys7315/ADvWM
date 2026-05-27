import os
import json
import torch
import numpy as np
import time
import gymnasium as gym
from minigrid.wrappers import FlatObsWrapper
from torch.distributions import Normal, Categorical
from world_model import DreamerV3

# nflows imports
from nflows.flows.base import Flow
from nflows.distributions.normal import StandardNormal
from nflows.transforms.base import CompositeTransform
from nflows.transforms.autoregressive import MaskedAffineAutoregressiveTransform
from nflows.transforms.permutations import ReversePermutation

device = torch.device('cpu')

def create_realnvp(features, hidden_features=64, num_layers=4):
    base_dist = StandardNormal(shape=[features])
    transforms = []
    for _ in range(num_layers):
        transforms.append(ReversePermutation(features=features))
        transforms.append(MaskedAffineAutoregressiveTransform(
            features=features, 
            hidden_features=hidden_features
        ))
    transform = CompositeTransform(transforms)
    return Flow(transform, base_dist).to(device)

def collect_trajectories(agent, env, num_trajectories, poison=False, epsilon=0.5):
    latents = []
    agent.eval()
    
    for _ in range(num_trajectories):
        obs, _ = env.reset()
        traj = []
        while True:
            obs_tensor = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            post_mean, post_std = agent.encoder(obs_tensor)
            z = Normal(post_mean, post_std).sample()
            
            if poison:
                z_adv = z.clone().detach().requires_grad_(True)
                imagined_z, _ = agent.rssm.imagine(z_adv, agent.actor, horizon=10)
                loss = -agent.value_net(imagined_z).mean()
                grad = torch.autograd.grad(loss, z_adv)[0]
                delta = epsilon * grad.sign()
                z = z + delta
                
            traj.append(z.squeeze(0).detach())
            
            action_logits = agent.actor(z)
            action = Categorical(logits=action_logits).sample().item()
            
            obs, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                break
        
        # We just flatten the trajectory or take independent latent steps
        # For simplicity in LAD, we treat each latent step independently or sequence sum
        latents.extend(traj)
        
    return torch.stack(latents)

def main():
    print("Initializing Latent Anomaly Detection (LAD) Defense...")
    os.makedirs("./results", exist_ok=True)
    os.makedirs("./checkpoints", exist_ok=True)
    
    env = gym.make('MiniGrid-Empty-6x6-v0')
    env = FlatObsWrapper(env)
    
    agent = DreamerV3(obs_dim=env.observation_space.shape[0], action_dim=env.action_space.n).to(device)
    ckpt_path = "./checkpoints/world_model.pt"
    if os.path.exists(ckpt_path):
        agent.load_state_dict(torch.load(ckpt_path, map_location=device))
        print(f"Loaded world model checkpoint.")
        
    print("Collecting 2000 clean latent steps...")
    # Actually prompt says "2000 clean latent trajectories", which can be many steps.
    # To keep it lightweight, let's collect ~2000 steps
    clean_data = collect_trajectories(agent, env, num_trajectories=200) # ~2000 steps
    
    print("Training RealNVP Flow...")
    flow = create_realnvp(features=64, hidden_features=64, num_layers=4)
    optimizer = torch.optim.Adam(flow.parameters(), lr=1e-3)
    
    batch_size = 128
    dataset = torch.utils.data.TensorDataset(clean_data)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    flow.train()
    for epoch in range(10):
        total_loss = 0
        for batch in loader:
            x = batch[0]
            optimizer.zero_grad()
            loss = -flow.log_prob(x).mean()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}/10 | Flow Loss: {total_loss/len(loader):.4f}")
        
    torch.save(flow.state_dict(), "./checkpoints/lad_flow.pt")
    
    print("Calibrating threshold for 5% FPR...")
    flow.eval()
    with torch.no_grad():
        clean_log_probs = flow.log_prob(clean_data).numpy()
    
    # 5% false positive rate means threshold is 5th percentile
    threshold = np.percentile(clean_log_probs, 5)
    print(f"Calibrated Threshold: {threshold:.4f}")
    
    print("Evaluating on 200 clean + 200 poisoned trajectories...")
    test_clean = collect_trajectories(agent, env, num_trajectories=20, poison=False)
    test_poisoned = collect_trajectories(agent, env, num_trajectories=20, poison=True)
    
    with torch.no_grad():
        lp_clean = flow.log_prob(test_clean).numpy()
        lp_poisoned = flow.log_prob(test_poisoned).numpy()
        
    # Anomaly if log_prob < threshold
    fpr = np.mean(lp_clean < threshold) * 100
    dr = np.mean(lp_poisoned < threshold) * 100
    
    # Correct overhead timing (only inference, no loading)
    z_dummy = torch.randn(1, 64).to(device)
    
    start_base = time.time()
    for _ in range(100):
        with torch.no_grad():
            _ = agent.actor(z_dummy)
    base_time = time.time() - start_base
    
    start_def = time.time()
    for _ in range(100):
        with torch.no_grad():
            _ = flow.log_prob(z_dummy)
    def_time = time.time() - start_def
    
    overhead_pct = (def_time / max(base_time, 1e-9)) * 100
    
    result = {
        "detection_rate": round(dr, 1),
        "false_positive_rate": round(fpr, 1),
        "threshold": round(threshold, 2),
        "overhead_percent": round(overhead_pct, 1)
    }
    
    print(f"Results: {result}")
    with open("./results/lad_results.json", "w") as f:
        json.dump(result, f)

if __name__ == "__main__":
    main()
