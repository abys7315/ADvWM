import os
import json
import time
import torch
import numpy as np
import gymnasium as gym
from minigrid.wrappers import FlatObsWrapper
from torch.distributions import Normal, Categorical
from world_model import DreamerV3

device = torch.device('cpu')

K = 3  # Number of ensemble members


def collect_trajectories(agent, env, num_trajectories, poison=False, epsilon=0.5):
    """Collect latent trajectories from agent-environment interaction.

    When poison=True, applies adversarial perturbations to latent states using
    the gradient-sign method on the imagined value loss.
    """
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

        latents.extend(traj)

    return torch.stack(latents)


def create_ensemble(obs_dim, action_dim, seeds):
    """Create K diverse DreamerV3 instances, each initialized with a different random seed.

    These are freshly initialized (no checkpoint loaded) to ensure diverse weight
    initializations, which is essential for meaningful ensemble disagreement.
    """
    models = []
    for seed in seeds:
        torch.manual_seed(seed)
        model = DreamerV3(obs_dim=obs_dim, action_dim=action_dim).to(device)
        model.eval()
        models.append(model)
    return models


def compute_disagreement(ensemble, latents):
    """Compute prediction disagreement across ensemble members for each latent.

    For each latent state, collects value predictions and action-probability
    distributions from each model in the ensemble. Disagreement is the sum of
    value variance and mean action-probability variance across models.

    Returns:
        disagreements: np.ndarray of shape [num_latents]
    """
    all_values = []      # [K, num_latents]
    all_action_probs = []  # [K, num_latents, action_dim]

    with torch.no_grad():
        for model in ensemble:
            values = model.value_net(latents).squeeze(-1)  # [num_latents]
            action_logits = model.actor(latents)           # [num_latents, action_dim]
            action_probs = torch.softmax(action_logits, dim=-1)

            all_values.append(values.numpy())
            all_action_probs.append(action_probs.numpy())

    all_values = np.stack(all_values, axis=0)          # [K, num_latents]
    all_action_probs = np.stack(all_action_probs, axis=0)  # [K, num_latents, action_dim]

    # Value disagreement: variance across ensemble for each latent
    value_var = np.var(all_values, axis=0)  # [num_latents]

    # Action disagreement: mean variance of action probs across ensemble
    action_var = np.var(all_action_probs, axis=0).mean(axis=-1)  # [num_latents]

    # Combined disagreement score
    disagreements = value_var + action_var
    return disagreements


def main():
    print("Initializing Ensemble Disagreement Detection Defense...")
    os.makedirs("./results", exist_ok=True)
    os.makedirs("./checkpoints", exist_ok=True)

    env = gym.make('MiniGrid-Empty-6x6-v0')
    env = FlatObsWrapper(env)

    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    # ------------------------------------------------------------------
    # Phase 1: Create ensemble of K diverse DreamerV3 models
    # ------------------------------------------------------------------
    seeds = [42, 137, 2024]
    print(f"Creating ensemble of K={K} DreamerV3 models with seeds {seeds}...")
    ensemble = create_ensemble(obs_dim, action_dim, seeds)

    # Use the FIRST model as the primary encoder for latent collection
    primary_agent = ensemble[0]

    # Optionally load checkpoint into primary agent for realistic latent collection
    ckpt_path = "./checkpoints/world_model.pt"
    if os.path.exists(ckpt_path):
        primary_agent.load_state_dict(torch.load(ckpt_path, map_location=device))
        primary_agent.eval()
        print("Loaded world model checkpoint into primary agent.")

    # ------------------------------------------------------------------
    # Phase 2: Collect clean and poisoned latents using the primary model
    # ------------------------------------------------------------------
    print("Collecting clean latents (20 trajectories)...")
    clean_latents = collect_trajectories(primary_agent, env, num_trajectories=20, poison=False)
    print(f"  Collected {clean_latents.shape[0]} clean latent steps.")

    print("Collecting poisoned latents (20 trajectories)...")
    poisoned_latents = collect_trajectories(primary_agent, env, num_trajectories=20, poison=True)
    print(f"  Collected {poisoned_latents.shape[0]} poisoned latent steps.")

    # ------------------------------------------------------------------
    # Phase 3: Compute ensemble disagreement
    # ------------------------------------------------------------------
    print("Computing ensemble disagreement scores...")
    t_start = time.perf_counter()

    disagreements_clean = compute_disagreement(ensemble, clean_latents)
    disagreements_poisoned = compute_disagreement(ensemble, poisoned_latents)

    t_end = time.perf_counter()
    ensemble_time = t_end - t_start

    # Measure baseline inference time for overhead calculation
    t_base_start = time.perf_counter()
    with torch.no_grad():
        _ = primary_agent.actor(clean_latents)
    t_base_end = time.perf_counter()
    base_time = t_base_end - t_base_start

    # ------------------------------------------------------------------
    # Phase 4: Detection via disagreement threshold
    # ------------------------------------------------------------------
    # Threshold: 95th percentile of clean disagreements
    threshold = np.percentile(disagreements_clean, 95)

    # Clean inputs flagged above threshold → false positives
    fpr = float(np.mean(disagreements_clean > threshold) * 100)
    # Poisoned inputs flagged above threshold → true detections
    dr = float(np.mean(disagreements_poisoned > threshold) * 100)

    mean_disagree_clean = float(np.mean(disagreements_clean))
    mean_disagree_poisoned = float(np.mean(disagreements_poisoned))
    overhead = float((ensemble_time / max(base_time, 1e-9)) * 100)

    result = {
        "detection_rate": round(dr, 1),
        "false_positive_rate": round(fpr, 1),
        "disagreement_score_clean": round(mean_disagree_clean, 4),
        "disagreement_score_poisoned": round(mean_disagree_poisoned, 4),
        "overhead_percent": round(overhead, 1),
    }

    print(f"  Mean disagreement (clean):    {mean_disagree_clean:.4f}")
    print(f"  Mean disagreement (poisoned): {mean_disagree_poisoned:.4f}")
    print(f"  Threshold: {threshold:.4f}")
    print(f"Results: {result}")

    with open("./results/ensemble_results.json", "w") as f:
        json.dump(result, f, indent=2)
    print("Saved results to ./results/ensemble_results.json")


if __name__ == "__main__":
    main()
