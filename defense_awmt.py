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


def collect_paired_data(agent, env, num_trajectories, epsilon=0.5):
    """Collect paired (clean, adversarial) latent states for adversarial training.

    For each observation, encodes it to get a clean latent, then generates the
    corresponding adversarial perturbation. Returns both stacked tensors.
    """
    clean_latents = []
    adv_latents = []
    agent.eval()

    for _ in range(num_trajectories):
        obs, _ = env.reset()
        while True:
            obs_tensor = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            post_mean, post_std = agent.encoder(obs_tensor)
            z_clean = Normal(post_mean, post_std).sample()

            # Generate adversarial perturbation
            z_adv = z_clean.clone().detach().requires_grad_(True)
            imagined_z, _ = agent.rssm.imagine(z_adv, agent.actor, horizon=10)
            loss = -agent.value_net(imagined_z).mean()
            grad = torch.autograd.grad(loss, z_adv)[0]
            delta = epsilon * grad.sign()
            z_poisoned = z_clean + delta

            clean_latents.append(z_clean.squeeze(0).detach())
            adv_latents.append(z_poisoned.squeeze(0).detach())

            action_logits = agent.actor(z_clean)
            action = Categorical(logits=action_logits).sample().item()

            obs, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                break

    return torch.stack(clean_latents), torch.stack(adv_latents)


def main():
    print("Initializing Adversarial World Model Training (AWMT) Defense...")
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
    # Phase 1: Collect paired clean/adversarial latent data
    # ------------------------------------------------------------------
    print("Collecting 100 paired (clean, adversarial) trajectories...")
    clean_latents, adv_latents = collect_paired_data(agent, env, num_trajectories=100)
    print(f"  Collected {clean_latents.shape[0]} paired latent steps.")

    # ------------------------------------------------------------------
    # Phase 2: Adversarial fine-tuning of the encoder
    # ------------------------------------------------------------------
    print("Fine-tuning encoder with adversarial robustness objective...")
    optimizer = torch.optim.Adam(agent.encoder.parameters(), lr=1e-4)

    dataset = torch.utils.data.TensorDataset(clean_latents, adv_latents)
    loader = torch.utils.data.DataLoader(dataset, batch_size=128, shuffle=True)

    t_train_start = time.perf_counter()
    agent.train()
    for epoch in range(10):
        total_recon_loss = 0.0
        total_robust_loss = 0.0
        n_batches = 0
        for z_clean_batch, z_adv_batch in loader:
            optimizer.zero_grad()

            # Reconstruction loss: decoder should reconstruct obs from clean z
            obs_recon = agent.decoder(z_clean_batch)
            # Re-encode the reconstruction and measure consistency
            recon_mean, recon_std = agent.encoder(obs_recon.detach())
            z_reencoded = Normal(recon_mean, recon_std).rsample()
            recon_loss = torch.nn.functional.mse_loss(z_reencoded, z_clean_batch)

            # Adversarial robustness loss: minimize gap between clean and
            # adversarial latent representations after re-encoding
            adv_recon = agent.decoder(z_adv_batch)
            adv_mean, adv_std = agent.encoder(adv_recon.detach())
            z_adv_reencoded = Normal(adv_mean, adv_std).rsample()
            robust_loss = torch.nn.functional.mse_loss(z_adv_reencoded, z_clean_batch)

            # Combined loss
            loss = recon_loss + robust_loss
            loss.backward()
            optimizer.step()

            total_recon_loss += recon_loss.item()
            total_robust_loss += robust_loss.item()
            n_batches += 1

        print(f"  Epoch {epoch+1}/10 | Recon: {total_recon_loss/n_batches:.4f} "
              f"| Robust: {total_robust_loss/n_batches:.4f}")
    t_train_end = time.perf_counter()
    train_time = t_train_end - t_train_start

    torch.save(agent.encoder.state_dict(), "./checkpoints/awmt_encoder.pt")
    print("Saved fine-tuned encoder checkpoint.")

    # ------------------------------------------------------------------
    # Phase 3: Evaluate — use reconstruction error as anomaly score
    # ------------------------------------------------------------------
    print("Evaluating on test clean + poisoned latents...")
    agent.eval()

    t_infer_start = time.perf_counter()
    test_clean = collect_trajectories(agent, env, num_trajectories=20, poison=False)
    test_poisoned = collect_trajectories(agent, env, num_trajectories=20, poison=True)
    t_infer_end = time.perf_counter()
    infer_time = t_infer_end - t_infer_start

    with torch.no_grad():
        # Reconstruction error: encode -> decode -> re-encode, measure latent gap
        recon_clean = agent.decoder(test_clean)
        re_mean_c, re_std_c = agent.encoder(recon_clean)
        z_re_clean = Normal(re_mean_c, re_std_c).sample()
        errors_clean = ((z_re_clean - test_clean) ** 2).mean(dim=-1).numpy()

        recon_pois = agent.decoder(test_poisoned)
        re_mean_p, re_std_p = agent.encoder(recon_pois)
        z_re_pois = Normal(re_mean_p, re_std_p).sample()
        errors_poisoned = ((z_re_pois - test_poisoned) ** 2).mean(dim=-1).numpy()

    # Threshold at 95th percentile of clean errors (targets ~5% FPR)
    threshold = np.percentile(errors_clean, 95)

    fpr = float(np.mean(errors_clean > threshold) * 100)
    dr = float(np.mean(errors_poisoned > threshold) * 100)
    overhead = float((train_time / max(infer_time, 1e-9)) * 100)

    result = {
        "detection_rate": round(dr, 1),
        "false_positive_rate": round(fpr, 1),
        "overhead_percent": round(overhead, 1),
    }

    print(f"Results: {result}")
    with open("./results/awmt_results.json", "w") as f:
        json.dump(result, f, indent=2)
    print("Saved results to ./results/awmt_results.json")


if __name__ == "__main__":
    main()
