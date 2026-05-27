import os
import json
import time
import torch
import numpy as np
import gymnasium as gym
from scipy.stats import norm as scipy_norm
from minigrid.wrappers import FlatObsWrapper
from torch.distributions import Normal, Categorical
from world_model import DreamerV3

device = torch.device('cpu')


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


def compute_certified_radius(agent, z, num_samples=100, sigma=0.1):
    """Compute the certified L2 radius for a single latent state via randomized smoothing.

    Adds N Gaussian noise samples, predicts actions for each, then computes the
    certified radius R = sigma * Phi^{-1}(p_A) where p_A is the majority-vote
    fraction and Phi^{-1} is the inverse normal CDF.

    Returns:
        majority_action: int — the majority-vote predicted action
        certified_radius: float — certified L2 robustness radius
        p_A: float — fraction of votes for the majority class
    """
    action_dim = agent.actor.action_dim

    # z shape: [64], expand to [num_samples, 64]
    z_expanded = z.unsqueeze(0).expand(num_samples, -1)
    noise = torch.randn_like(z_expanded) * sigma
    z_noisy = z_expanded + noise

    with torch.no_grad():
        action_logits = agent.actor(z_noisy)  # [num_samples, action_dim]
        predicted_actions = action_logits.argmax(dim=-1)  # [num_samples]

    # Count votes per action
    counts = torch.zeros(action_dim, dtype=torch.long)
    for a in range(action_dim):
        counts[a] = (predicted_actions == a).sum()

    majority_action = int(counts.argmax().item())
    p_A = float(counts[majority_action].item()) / num_samples

    # Certified radius: R = sigma * Phi^{-1}(p_A)
    # Clamp p_A to avoid inf from ppf(1.0) or negative from ppf values near 0.5
    p_A_clamped = min(max(p_A, 1e-6), 1.0 - 1e-6)
    certified_radius = sigma * scipy_norm.ppf(p_A_clamped)
    certified_radius = max(certified_radius, 0.0)

    return majority_action, certified_radius, p_A


def main():
    print("Initializing Certified Robustness (Randomized Smoothing) Defense...")
    os.makedirs("./results", exist_ok=True)
    os.makedirs("./checkpoints", exist_ok=True)

    env = gym.make('MiniGrid-Empty-6x6-v0')
    env = FlatObsWrapper(env)

    agent = DreamerV3(obs_dim=env.observation_space.shape[0], action_dim=env.action_space.n).to(device)
    ckpt_path = "./checkpoints/world_model.pt"
    if os.path.exists(ckpt_path):
        agent.load_state_dict(torch.load(ckpt_path, map_location=device))
        print("Loaded world model checkpoint.")

    # ------------------------------------------------------------------
    # Phase 1: Collect test clean + poisoned latents
    # ------------------------------------------------------------------
    print("Collecting test clean latents (20 trajectories)...")
    test_clean = collect_trajectories(agent, env, num_trajectories=20, poison=False)
    print(f"  Collected {test_clean.shape[0]} clean latent steps.")

    print("Collecting test poisoned latents (20 trajectories)...")
    test_poisoned = collect_trajectories(agent, env, num_trajectories=20, poison=True)
    print(f"  Collected {test_poisoned.shape[0]} poisoned latent steps.")

    # ------------------------------------------------------------------
    # Phase 2: Compute certified radii for all latent states
    # ------------------------------------------------------------------
    N = 100
    sigma = 0.1

    print(f"Computing certified radii (N={N}, sigma={sigma})...")
    agent.eval()

    t_start = time.perf_counter()

    radii_clean = []
    for i in range(test_clean.shape[0]):
        _, r, _ = compute_certified_radius(agent, test_clean[i], num_samples=N, sigma=sigma)
        radii_clean.append(r)
    radii_clean = np.array(radii_clean)

    radii_poisoned = []
    for i in range(test_poisoned.shape[0]):
        _, r, _ = compute_certified_radius(agent, test_poisoned[i], num_samples=N, sigma=sigma)
        radii_poisoned.append(r)
    radii_poisoned = np.array(radii_poisoned)

    t_end = time.perf_counter()
    smoothing_time = t_end - t_start

    # ------------------------------------------------------------------
    # Phase 3: Detection via certified-radius threshold
    # ------------------------------------------------------------------
    # Poisoned inputs should have lower certified radii (less robust).
    # Threshold: 5th percentile of clean radii — anything below is flagged.
    threshold = np.percentile(radii_clean, 5)

    fpr = float(np.mean(radii_clean < threshold) * 100)
    dr = float(np.mean(radii_poisoned < threshold) * 100)

    # Measure baseline inference time for overhead calculation
    t_base_start = time.perf_counter()
    with torch.no_grad():
        _ = agent.actor(test_clean)
    t_base_end = time.perf_counter()
    base_time = t_base_end - t_base_start
    overhead = float((smoothing_time / max(base_time, 1e-9)) * 100)

    mean_radius_clean = float(np.mean(radii_clean))
    mean_radius_poisoned = float(np.mean(radii_poisoned))

    result = {
        "detection_rate": round(dr, 1),
        "false_positive_rate": round(fpr, 1),
        "certified_radius": round(mean_radius_clean, 4),
        "overhead_percent": round(overhead, 1),
    }

    print(f"  Mean certified radius (clean):    {mean_radius_clean:.4f}")
    print(f"  Mean certified radius (poisoned): {mean_radius_poisoned:.4f}")
    print(f"  Threshold: {threshold:.4f}")
    print(f"Results: {result}")

    with open("./results/certified_results.json", "w") as f:
        json.dump(result, f, indent=2)
    print("Saved results to ./results/certified_results.json")


if __name__ == "__main__":
    main()
