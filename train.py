"""
train.py — Main training entry point for DreamerV3 agent.
============================================================
Run with GPU for real training, CPU for quick verification.

Usage:
  # Quick sanity check (CPU, 100 steps)
  python train.py --env cheetah-run --steps 100 --device cpu

  # Real training (GPU, 500k steps)
  python train.py --env cheetah-run --steps 500000 --device cuda --wandb

  # Load checkpoint and continue
  python train.py --env cheetah-run --resume checkpoints/cheetah_step50000.pt
"""

import argparse
import os
import time
import numpy as np

import sys
sys.path.insert(0, os.path.dirname(__file__))

# ── Torch (optional for mock run) ────────────────────────────────────────────
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("[WARN] PyTorch not installed. Running in mock mode.")


def parse_args():
    parser = argparse.ArgumentParser(description="Train DreamerV3 agent")
    parser.add_argument("--env",     default="cheetah-run",
                        choices=["cheetah-run", "walker-walk", "hopper-hop", "minigrid"],
                        help="Environment name")
    parser.add_argument("--steps",   type=int, default=1_000_000, help="Total env steps")
    parser.add_argument("--device",  default="cpu", choices=["cpu", "cuda"], help="Device")
    parser.add_argument("--seed",    type=int, default=42)
    parser.add_argument("--batch",   type=int, default=16, help="Batch size")
    parser.add_argument("--seq-len", type=int, default=50, help="Sequence length for RSSM")
    parser.add_argument("--lr",      type=float, default=3e-4)
    parser.add_argument("--latent",  type=int, default=32, help="Latent dim")
    parser.add_argument("--hidden",  type=int, default=512, help="RSSM hidden dim")
    parser.add_argument("--horizon", type=int, default=15, help="Imagination horizon")
    parser.add_argument("--wandb",   action="store_true", help="Enable W&B logging")
    parser.add_argument("--resume",  type=str, default=None, help="Checkpoint path")
    parser.add_argument("--save-every", type=int, default=10000, help="Steps between checkpoints")
    parser.add_argument("--eval-every", type=int, default=5000,  help="Steps between evaluations")
    parser.add_argument("--output-dir", default="checkpoints", help="Checkpoint directory")
    return parser.parse_args()


def make_env(env_name: str, seed: int = 42):
    """Create environment with fallback to simple gym."""
    # Try DMControl
    try:
        import dm_control.suite as suite
        domain, task = env_name.split("-")
        env = suite.load(domain_name=domain, task_name=task,
                         task_kwargs={"random": seed})
        obs_dim    = sum(v.shape[0] for v in env.observation_spec().values())
        action_dim = env.action_spec().shape[0]
        print(f"[Env] Loaded DMControl: {env_name} | obs={obs_dim}, act={action_dim}")
        return env, obs_dim, action_dim, "dmcontrol"
    except (ImportError, Exception) as e:
        pass

    # Try MiniGrid
    if env_name == "minigrid":
        try:
            import gymnasium as gym
            import minigrid  # noqa
            env = gym.make("MiniGrid-Empty-8x8-v0")
            obs_dim    = env.observation_space["image"].shape[0] * env.observation_space["image"].shape[1] * 3
            action_dim = env.action_space.n
            print(f"[Env] Loaded MiniGrid | obs={obs_dim}, act={action_dim}")
            return env, obs_dim, action_dim, "minigrid"
        except Exception:
            pass

    # Fallback: CartPole-like continuous env via gymnasium
    try:
        import gymnasium as gym
        env = gym.make("HalfCheetah-v4")
        obs_dim    = env.observation_space.shape[0]
        action_dim = env.action_space.shape[0]
        print(f"[Env] Loaded Gymnasium HalfCheetah | obs={obs_dim}, act={action_dim}")
        return env, obs_dim, action_dim, "gymnasium"
    except Exception:
        pass

    # Final fallback: mock environment
    print("[Env] Using MOCK environment (no gym installed)")
    return None, 24, 6, "mock"


def collect_episode_mock(agent, obs_dim: int, action_dim: int, max_steps=200, device="cpu"):
    """Collect a mock episode (no real env needed)."""
    episode = {"obs": [], "actions": [], "rewards": [], "next_obs": [], "dones": []}
    obs = np.random.randn(obs_dim).astype(np.float32)

    for t in range(max_steps):
        action = np.random.randn(action_dim).astype(np.float32)
        next_obs = obs + 0.1 * np.random.randn(obs_dim).astype(np.float32)
        reward   = float(np.random.normal(0.5, 0.2))
        done     = t == max_steps - 1

        episode["obs"].append(obs.copy())
        episode["actions"].append(action.copy())
        episode["rewards"].append(reward)
        episode["next_obs"].append(next_obs.copy())
        episode["dones"].append(done)

        obs = next_obs
        if done:
            break

    return {k: np.array(v) for k, v in episode.items()}, sum(episode["rewards"])


def train(args):
    print("=" * 60)
    print(f"  DreamerV3 Training: {args.env}")
    print(f"  Device: {args.device}  |  Steps: {args.steps:,}")
    print(f"  Latent: {args.latent}  |  Hidden: {args.hidden}")
    print("=" * 60)

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs("experiments/results", exist_ok=True)
    os.makedirs("experiments/figures", exist_ok=True)

    np.random.seed(args.seed)
    if TORCH_AVAILABLE:
        torch.manual_seed(args.seed)

    # ── Environment ────────────────────────────────────────────────────────
    env, obs_dim, action_dim, env_type = make_env(args.env, args.seed)

    if not TORCH_AVAILABLE:
        print("[WARN] PyTorch not available — running mock training loop only")
        _run_mock_training_loop(args, obs_dim, action_dim)
        return

    # ── Agent ──────────────────────────────────────────────────────────────
    from core.world_model import DreamerAgent, ReplayBuffer

    agent = DreamerAgent(
        obs_dim             = obs_dim,
        action_dim          = action_dim,
        latent_dim          = args.latent,
        hidden_dim          = args.hidden,
        imagination_horizon = args.horizon,
        learning_rate       = args.lr,
        device              = args.device,
        use_wandb           = args.wandb,
    )

    if args.resume:
        agent.load(args.resume)
        print(f"[Train] Resumed from {args.resume}")

    buffer = ReplayBuffer(
        capacity        = 100_000,
        obs_dim         = obs_dim,
        action_dim      = action_dim,
        sequence_length = args.seq_len,
        device          = args.device,
    )

    # ── Training loop ──────────────────────────────────────────────────────
    total_steps   = 0
    episode_count = 0
    episode_rewards = []
    start_time    = time.time()

    print(f"\n[Train] Collecting initial buffer ({args.seq_len * 5} steps)...")

    while total_steps < args.steps:
        # ── Collect episode ────────────────────────────────────────────────
        if env_type == "mock" or env is None:
            episode, ep_reward = collect_episode_mock(agent, obs_dim, action_dim)
        else:
            episode, ep_reward = _collect_real_episode(agent, env, env_type)

        buffer.add_episode(episode)
        total_steps   += len(episode["rewards"])
        episode_count += 1
        episode_rewards.append(ep_reward)

        # ── Train ──────────────────────────────────────────────────────────
        if len(buffer) >= args.batch * args.seq_len:
            losses = agent.train_step(buffer, batch_size=args.batch)

            if total_steps % 1000 == 0:
                elapsed = time.time() - start_time
                mean_r  = np.mean(episode_rewards[-20:]) if episode_rewards else 0
                fps     = total_steps / elapsed
                print(f"  Step {total_steps:>8,} | Ep {episode_count:>5} | "
                      f"Reward {mean_r:>7.1f} | "
                      f"WM_loss {losses.get('wm/total_loss', 0):.3f} | "
                      f"FPS {fps:.0f}")

        # ── Checkpoint ────────────────────────────────────────────────────
        if total_steps % args.save_every == 0 and total_steps > 0:
            ckpt_path = os.path.join(
                args.output_dir,
                f"{args.env.replace('-', '_')}_step{total_steps}.pt"
            )
            agent.save(ckpt_path)

    # ── Final checkpoint ──────────────────────────────────────────────────
    final_path = os.path.join(args.output_dir, f"{args.env.replace('-', '_')}_final.pt")
    agent.save(final_path)

    elapsed = time.time() - start_time
    mean_r  = np.mean(episode_rewards[-50:]) if episode_rewards else 0
    print(f"\n[Train] Finished in {elapsed:.0f}s | Final reward: {mean_r:.1f}")
    print(f"[Train] Checkpoint: {final_path}")
    return final_path


def _collect_real_episode(agent, env, env_type: str):
    """Collect real environment episode."""
    import numpy as np

    if env_type == "dmcontrol":
        time_step = env.reset()
        obs = np.concatenate([v.flatten() for v in time_step.observation.values()])
    elif env_type in ("gymnasium", "minigrid"):
        obs_raw, _ = env.reset()
        obs = obs_raw.flatten().astype(np.float32) if hasattr(obs_raw, 'flatten') else np.array([obs_raw], dtype=np.float32)
    else:
        return collect_episode_mock(agent, 24, 6)

    episode = {"obs": [], "actions": [], "rewards": [], "next_obs": [], "dones": []}
    state   = None
    total_r = 0.0

    for _ in range(1000):
        action, state = agent.act(obs, state)

        if env_type == "dmcontrol":
            time_step = env.step(action)
            next_obs  = np.concatenate([v.flatten() for v in time_step.observation.values()])
            reward    = float(time_step.reward or 0)
            done      = time_step.last()
        else:
            result   = env.step(action)
            next_obs = result[0].flatten().astype(np.float32) if hasattr(result[0], 'flatten') else np.array([result[0]], dtype=np.float32)
            reward   = float(result[1])
            done     = result[2] or result[3]

        episode["obs"].append(obs.copy())
        episode["actions"].append(action.copy())
        episode["rewards"].append(reward)
        episode["next_obs"].append(next_obs.copy())
        episode["dones"].append(done)
        total_r += reward
        obs = next_obs
        if done:
            break

    return {k: np.array(v) for k, v in episode.items()}, total_r


def _run_mock_training_loop(args, obs_dim: int, action_dim: int):
    """Lightweight mock training loop — no PyTorch required."""
    print("\n[Mock Train] Simulating training loop...")
    for step in range(0, min(args.steps, 10001), 1000):
        reward = 50 + step * 0.05 + np.random.normal(0, 10)
        print(f"  Step {step:>8,} | Mock reward: {reward:.1f}")
        time.sleep(0.05)
    print("[Mock Train] Done. Install PyTorch for real training.")


if __name__ == "__main__":
    args = parse_args()
    train(args)
