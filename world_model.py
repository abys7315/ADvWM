import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, Normal, kl_divergence

device = torch.device('cpu')

class Encoder(nn.Module):
    def __init__(self, obs_dim=147, hidden_size=128, latent_size=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_size),
            nn.ELU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ELU(),
            nn.Linear(hidden_size, latent_size * 2) # For mean and std of posterior
        )
        self.to(device)

    def forward(self, obs):
        x = self.net(obs)
        mean, log_std = torch.chunk(x, 2, dim=-1)
        std = torch.exp(log_std) + 1e-6
        return mean, std

class RSSM(nn.Module):
    def __init__(self, action_dim=7, latent_size=64, hidden_size=128):
        super().__init__()
        self.fc_state_action = nn.Linear(latent_size + action_dim, hidden_size)
        self.rnn = nn.GRUCell(hidden_size, hidden_size)
        self.fc_prior = nn.Linear(hidden_size, latent_size * 2) # For mean and std of prior
        
        self.to(device)
        self.hidden_size = hidden_size
        self.latent_size = latent_size

    def step_prior(self, z_t, a_t, h_t):
        # Calculate prior z_{t+1} from z_t and a_t
        x = torch.cat([z_t, a_t], dim=-1)
        x = F.elu(self.fc_state_action(x))
        h_next = self.rnn(x, h_t)
        
        prior_stats = self.fc_prior(h_next)
        prior_mean, prior_log_std = torch.chunk(prior_stats, 2, dim=-1)
        prior_std = torch.exp(prior_log_std) + 1e-6
        return prior_mean, prior_std, h_next

    def imagine(self, z_0, actor, horizon=10):
        # Roll out predictions for Actor-Critic training
        batch_size = z_0.shape[0]
        h_t = torch.zeros(batch_size, self.hidden_size, device=device)
        z_t = z_0
        
        imagined_z = []
        imagined_a_log_probs = []
        
        for _ in range(horizon):
            action_logits = actor(z_t)
            dist = Categorical(logits=action_logits)
            a_t_idx = dist.sample()
            a_log_prob = dist.log_prob(a_t_idx)
            
            # One-hot encode action
            a_t = F.one_hot(a_t_idx, num_classes=actor.action_dim).float()
            
            prior_mean, prior_std, h_t = self.step_prior(z_t, a_t, h_t)
            
            # Sample next z from prior for imagination
            prior_dist = Normal(prior_mean, prior_std)
            z_t = prior_dist.rsample()
            
            imagined_z.append(z_t)
            imagined_a_log_probs.append(a_log_prob)
            
        return torch.stack(imagined_z, dim=0), torch.stack(imagined_a_log_probs, dim=0)

class Decoder(nn.Module):
    def __init__(self, latent_size=64, hidden_size=128, obs_dim=147):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_size, hidden_size),
            nn.ELU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ELU(),
            nn.Linear(hidden_size, obs_dim)
        )
        self.to(device)

    def forward(self, z):
        return self.net(z)

class RewardPredictor(nn.Module):
    def __init__(self, latent_size=64, hidden_size=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_size, hidden_size),
            nn.ELU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ELU(),
            nn.Linear(hidden_size, 1)
        )
        self.to(device)

    def forward(self, z):
        return self.net(z)

class ValueNetwork(nn.Module):
    def __init__(self, latent_size=64, hidden_size=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_size, hidden_size),
            nn.ELU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ELU(),
            nn.Linear(hidden_size, 1)
        )
        self.to(device)

    def forward(self, z):
        return self.net(z)

class ActorNetwork(nn.Module):
    def __init__(self, latent_size=64, hidden_size=128, action_dim=7):
        super().__init__()
        self.action_dim = action_dim
        self.net = nn.Sequential(
            nn.Linear(latent_size, hidden_size),
            nn.ELU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ELU(),
            nn.Linear(hidden_size, action_dim)
        )
        self.to(device)

    def forward(self, z):
        return self.net(z)

class DreamerV3(nn.Module):
    def __init__(self, obs_dim=147, action_dim=7, latent_size=64, hidden_size=128):
        super().__init__()
        self.encoder = Encoder(obs_dim, hidden_size, latent_size)
        self.rssm = RSSM(action_dim, latent_size, hidden_size)
        self.decoder = Decoder(latent_size, hidden_size, obs_dim)
        self.reward_net = RewardPredictor(latent_size, hidden_size)
        self.value_net = ValueNetwork(latent_size, hidden_size)
        self.actor = ActorNetwork(latent_size, hidden_size, action_dim)
        self.to(device)
