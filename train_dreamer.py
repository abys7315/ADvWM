import os
import json
import time
import random
import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Normal, Categorical, kl_divergence
import gymnasium as gym
from minigrid.wrappers import FlatObsWrapper
from world_model import DreamerV3

device = torch.device('cpu')

class ReplayBuffer:
    def __init__(self, capacity=10000):
        self.buffer = []
        self.capacity = capacity
        self.position = 0

    def add(self, obs, action, reward, next_obs, done):
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.position] = (obs, action, reward, next_obs, done)
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size, sequence_length=1):
        # Sample sequence_length consecutive transitions
        # For simplicity in this lightweight version, we'll just do 1-step transitions for WM training
        batch = random.sample(self.buffer, batch_size)
        obs, actions, rewards, next_obs, dones = zip(*batch)
        return (
            torch.tensor(np.array(obs), dtype=torch.float32, device=device),
            torch.tensor(np.array(actions), dtype=torch.int64, device=device),
            torch.tensor(np.array(rewards), dtype=torch.float32, device=device).unsqueeze(1),
            torch.tensor(np.array(next_obs), dtype=torch.float32, device=device),
            torch.tensor(np.array(dones), dtype=torch.float32, device=device).unsqueeze(1)
        )
        
    def __len__(self):
        return len(self.buffer)

def reward_shaping(obs, env):
    # obs is flat. Let's use agent pos if available, but FlatObsWrapper hides it.
    # We can access env.unwrapped.agent_pos.
    agent_pos = env.unwrapped.agent_pos
    goal_pos = (env.unwrapped.width - 2, env.unwrapped.height - 2)
    dist = abs(agent_pos[0] - goal_pos[0]) + abs(agent_pos[1] - goal_pos[1])
    # Closer = higher reward. Max dist is approx width+height.
    # Base reward is 0 unless goal is reached.
    return -0.01 * dist

def main():
    print("Initializing DreamerV3 Real Training on CPU...")
    os.makedirs("./checkpoints", exist_ok=True)

    env = gym.make('MiniGrid-Empty-6x6-v0')
    env = FlatObsWrapper(env)
    
    obs_dim = env.observation_space.shape[0] # 147
    action_dim = env.action_space.n # 7

    agent = DreamerV3(obs_dim=obs_dim, action_dim=action_dim).to(device)
    optimizer_wm = torch.optim.Adam(
        list(agent.encoder.parameters()) + 
        list(agent.rssm.parameters()) + 
        list(agent.decoder.parameters()) + 
        list(agent.reward_net.parameters()), lr=1e-3
    )
    optimizer_actor = torch.optim.Adam(agent.actor.parameters(), lr=1e-4)
    optimizer_value = torch.optim.Adam(agent.value_net.parameters(), lr=1e-3)

    buffer = ReplayBuffer(capacity=50000)
    
    total_steps = 5000
    batch_size = 64
    
    obs, _ = env.reset()
    episode_reward = 0
    episode_count = 0
    
    start_time = time.time()
    
    for step in range(1, total_steps + 1):
        # 1. Environment Step (Epsilon greedy for exploration)
        agent.eval()
        with torch.no_grad():
            obs_tensor = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            post_mean, post_std = agent.encoder(obs_tensor)
            post_dist = Normal(post_mean, post_std)
            z_t = post_dist.sample()
            
            if random.random() < max(0.1, 1.0 - step/2000.0):
                action = env.action_space.sample()
            else:
                action_logits = agent.actor(z_t)
                action = Categorical(logits=action_logits).sample().item()
                
        next_obs, env_reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        
        # Reward shaping
        shaped_reward = env_reward + reward_shaping(next_obs, env)
        episode_reward += env_reward # track actual reward
        
        buffer.add(obs, action, shaped_reward, next_obs, done)
        obs = next_obs
        
        if done:
            obs, _ = env.reset()
            episode_count += 1
            episode_reward = 0

        # 2. Training Step
        if len(buffer) < batch_size:
            continue
            
        agent.train()
        b_obs, b_act, b_rew, b_next_obs, b_done = buffer.sample(batch_size)
        
        # --- World Model Update ---
        optimizer_wm.zero_grad()
        
        # Encode current obs (Posterior for t)
        post_mean, post_std = agent.encoder(b_obs)
        post_dist = Normal(post_mean, post_std)
        z_t = post_dist.rsample()
        
        # Decoder reconstruction loss
        recon_obs = agent.decoder(z_t)
        loss_recon = F.mse_loss(recon_obs, b_obs)
        
        # Reward prediction loss
        pred_rew = agent.reward_net(z_t)
        loss_rew = F.mse_loss(pred_rew, b_rew)
        
        # RSSM Prior for t+1
        # For simplicity, we assume h_t is zeros for 1-step, but realistically it's maintained
        h_t = torch.zeros(batch_size, agent.rssm.hidden_size, device=device)
        b_act_onehot = F.one_hot(b_act, num_classes=action_dim).float()
        prior_mean, prior_std, _ = agent.rssm.step_prior(z_t, b_act_onehot, h_t)
        prior_dist = Normal(prior_mean, prior_std)
        
        # Encode next obs (Posterior for t+1)
        next_post_mean, next_post_std = agent.encoder(b_next_obs)
        next_post_dist = Normal(next_post_mean, next_post_std)
        
        # Explicit KL Divergence between Posterior and Prior
        loss_kl = kl_divergence(next_post_dist, prior_dist).mean()
        
        loss_wm = loss_recon + loss_rew + 0.1 * loss_kl
        loss_wm.backward()
        optimizer_wm.step()
        
        # --- Actor-Critic Update (REINFORCE) ---
        optimizer_actor.zero_grad()
        optimizer_value.zero_grad()
        
        # Imagine trajectories from current z_t
        imagined_z, imagined_a_log_probs = agent.rssm.imagine(z_t.detach(), agent.actor, horizon=10)
        
        # Calculate returns (using value network to estimate future reward)
        # For a true REINFORCE with baseline, we compute V(z)
        # Trajectory shape: (horizon, batch, latent_size)
        returns = torch.zeros(batch_size, device=device)
        actor_loss = 0
        value_loss = 0
        
        for t in reversed(range(10)):
            z_img = imagined_z[t]
            r_img = agent.reward_net(z_img).squeeze(-1) # (batch,)
            returns = r_img + 0.99 * returns
            
            # Value baseline
            v_pred = agent.value_net(z_img).squeeze(-1)
            advantage = returns.detach() - v_pred
            
            value_loss += advantage.pow(2).mean()
            
            # REINFORCE: maximize log_prob * advantage => minimize -log_prob * advantage.detach()
            actor_loss -= (imagined_a_log_probs[t] * advantage.detach()).mean()
            
        value_loss = value_loss / 10
        actor_loss = actor_loss / 10
        
        # Update Actor
        actor_loss.backward(retain_graph=True)
        optimizer_actor.step()
        
        # Update Value
        value_loss.backward()
        optimizer_value.step()
        
        if step % 100 == 0:
            print(f"Step {step}/{total_steps} | Ep {episode_count} | WM Loss: {loss_wm.item():.4f} | KL: {loss_kl.item():.4f} | Actor Loss: {actor_loss.item():.4f}")
            
        if step % 500 == 0:
            ckpt_path = "./checkpoints/world_model.pt"
            torch.save(agent.state_dict(), ckpt_path)
            
    print("Training complete. Checkpoint saved.")

if __name__ == "__main__":
    main()
