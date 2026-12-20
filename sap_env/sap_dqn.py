import os
import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from sap_env import SuperAutoPetsEnv


# ----------------------------------------------------------------------
# 1. Q-Network (MLP for flat normalized state vector)
# ----------------------------------------------------------------------
class QNetwork(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, act_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ----------------------------------------------------------------------
# 2. Replay Buffer with Action Mask Storage
# ----------------------------------------------------------------------
class MaskedReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int, act_dim: int):
        self.capacity = capacity
        self.ptr = 0
        self.size = 0

        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros((capacity,), dtype=np.int64)
        self.rewards = np.zeros((capacity,), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.dones = np.zeros((capacity,), dtype=np.float32)
        self.next_masks = np.zeros((capacity, act_dim), dtype=bool)

    def add(self, obs, action, reward, next_obs, done, next_mask):
        self.obs[self.ptr] = obs
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_obs[self.ptr] = next_obs
        self.dones[self.ptr] = float(done)
        self.next_masks[self.ptr] = next_mask

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device: torch.device):
        idxs = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.as_tensor(self.obs[idxs], device=device),
            torch.as_tensor(self.actions[idxs], device=device),
            torch.as_tensor(self.rewards[idxs], device=device),
            torch.as_tensor(self.next_obs[idxs], device=device),
            torch.as_tensor(self.dones[idxs], device=device),
            torch.as_tensor(self.next_masks[idxs], device=device),
        )


# ----------------------------------------------------------------------
# 3. Masked Action Selection
# ----------------------------------------------------------------------
@torch.no_grad()
def select_action(
    q_net: QNetwork,
    obs: np.ndarray,
    mask: np.ndarray,
    epsilon: float,
    device: torch.device,
) -> int:
    legal_actions = np.flatnonzero(mask)
    if len(legal_actions) == 0:
        return 0  # Fallback to End Turn

    if random.random() < epsilon:
        return int(np.random.choice(legal_actions))

    obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
    q_vals = q_net(obs_t).squeeze(0)
    mask_t = torch.as_tensor(mask, dtype=torch.bool, device=device)
    q_vals[~mask_t] = -float("inf")
    return int(torch.argmax(q_vals).item())


# ----------------------------------------------------------------------
# 4. Schedule Helpers
# ----------------------------------------------------------------------
def linear_schedule(start: float, end: float, step: int, total_steps: int) -> float:
    frac = min(1.0, max(0.0, step / max(1, total_steps)))
    return start + frac * (end - start)


def self_play_schedule(step: int, warmup_steps: int, ramp_steps: int, max_prob: float = 0.9) -> float:
    if step < warmup_steps:
        return 0.0
    frac = min(1.0, (step - warmup_steps) / max(1, ramp_steps))
    return frac * max_prob


# ----------------------------------------------------------------------
# 5. Training Loop
# ----------------------------------------------------------------------
def train(
    total_steps: int = 500_000,
    batch_size: int = 128,
    buffer_size: int = 100_000,
    learning_starts: int = 5_000,
    train_freq: int = 4,
    target_update_freq: int = 2_000,
    gamma: float = 0.99,
    lr: float = 1e-4,
    eps_start: float = 1.0,
    eps_end: float = 0.05,
    eps_decay_steps: int = 250_000,
    shaping_anneal_steps: int = 250_000,
    self_play_warmup_steps: int = 50_000,
    self_play_ramp_steps: int = 150_000,
    self_play_max_prob: float = 0.9,
    save_dir: str = "checkpoints",
    seed: int = 42,
):
    os.makedirs(save_dir, exist_ok=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Masked Double DQN on device: {device}")

    env = SuperAutoPetsEnv(max_turns=20, shaping_weight=1.0)
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.n

    q_net = QNetwork(obs_dim, act_dim).to(device)
    target_net = QNetwork(obs_dim, act_dim).to(device)
    target_net.load_state_dict(q_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(q_net.parameters(), lr=lr)
    loss_fn = nn.SmoothL1Loss()  # Huber loss for stability
    buffer = MaskedReplayBuffer(buffer_size, obs_dim, act_dim)

    obs, info = env.reset(seed=seed)
    ep_reward = 0.0
    ep_count = 0

    recent_rewards = deque(maxlen=50)
    recent_wins = deque(maxlen=50)
    recent_turns = deque(maxlen=50)
    recent_losses = deque(maxlen=200)

    for step in range(1, total_steps + 1):
        # Update schedules
        epsilon = linear_schedule(eps_start, eps_end, step, eps_decay_steps)
        alpha = linear_schedule(1.0, 0.0, step, shaping_anneal_steps)
        sp_prob = self_play_schedule(
            step, self_play_warmup_steps, self_play_ramp_steps, self_play_max_prob
        )
        env.set_shaping_weight(alpha)
        env.set_self_play_prob(sp_prob)

        mask = env.action_masks()
        action = select_action(q_net, obs, mask, epsilon, device)
        next_obs, reward, terminated, truncated, next_info = env.step(action)
        done = terminated or truncated
        next_mask = env.action_masks()

        # Only a real ending stops bootstrapping; hitting max_turns does not
        buffer.add(obs, action, reward, next_obs, terminated, next_mask)
        ep_reward += reward
        obs = next_obs

        if done:
            ep_count += 1
            recent_rewards.append(ep_reward)
            recent_wins.append(next_info.get("wins", 0))
            recent_turns.append(next_info.get("turn", 1))

            obs, info = env.reset()
            ep_reward = 0.0

        # Double DQN Gradient Update
        if step >= learning_starts and step % train_freq == 0 and buffer.size >= batch_size:
            b_obs, b_act, b_rew, b_next_obs, b_done, b_next_mask = buffer.sample(
                batch_size, device
            )

            # Current Q(s, a)
            q_values = q_net(b_obs).gather(1, b_act.unsqueeze(1)).squeeze(1)

            with torch.no_grad():
                # Online network chooses best LEGAL next action
                next_q_online = q_net(b_next_obs)
                next_q_online[~b_next_mask] = -float("inf")
                best_next_actions = next_q_online.argmax(dim=1, keepdim=True)

                # Target network evaluates that action
                next_q_target = target_net(b_next_obs).gather(1, best_next_actions).squeeze(1)
                targets = b_rew + gamma * (1.0 - b_done) * next_q_target

            loss = loss_fn(q_values, targets)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(q_net.parameters(), max_norm=10.0)
            optimizer.step()
            recent_losses.append(loss.item())

        # Hard target network sync
        if step % target_update_freq == 0:
            target_net.load_state_dict(q_net.state_dict())

        # Periodic logging & checkpointing
        if step % 10_000 == 0 and len(recent_rewards) > 0:
            pool_total = sum(len(q) for q in env.opponent_pool.values())
            avg_loss = float(np.mean(recent_losses)) if recent_losses else 0.0
            print(
                f"Step {step:>7d}/{total_steps} | "
                f"Ep {ep_count:>5d} | "
                f"Rew {np.mean(recent_rewards):>6.2f} | "
                f"Wins {np.mean(recent_wins):>4.2f} | "
                f"Turn {np.mean(recent_turns):>4.1f} | "
                f"Loss {avg_loss:>6.4f} | "
                f"eps {epsilon:.2f} | "
                f"alpha {alpha:.2f} | "
                f"sp {sp_prob:.2f} | "
                f"pool {pool_total}"
            )

        if step % 50_000 == 0:
            ckpt_path = os.path.join(save_dir, f"dqn_step_{step}.pt")
            torch.save(q_net.state_dict(), ckpt_path)
            print(f"Saved checkpoint: {ckpt_path}")

    final_path = os.path.join(save_dir, "dqn_final.pt")
    torch.save(q_net.state_dict(), final_path)
    print(f"Training complete. Saved final model to {final_path}")


if __name__ == "__main__":
    train()
