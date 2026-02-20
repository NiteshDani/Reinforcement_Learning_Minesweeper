#!/usr/bin/env python3
"""Quick training test with improvements - should reach 20-30% in 50k steps."""

import torch
import numpy as np
from collections import deque
import random

from minesweeper_env import MinesweeperEnv
from agents import DDQNAgent, DuelingDQNNetwork

print("=" * 80)
print("QUICK TRAINING TEST WITH IMPROVEMENTS")
print("=" * 80)

# Create environment
env = MinesweeperEnv(height=6, width=6, mine_density=0.15)

# Create agent with IMPROVED hyperparameters
agent = DDQNAgent(
    obs_shape=(6, 6, 11),
    n_actions=36,
    network_class=DuelingDQNNetwork,
    gamma=0.95,  # Lower gamma
    lr=0.001,  # 4× higher LR
    batch_size=32,
    buffer_size=100000,
    device='cpu'
)

# Training settings
total_steps = 50000  # Quick test
epsilon_start = 1.0
epsilon_end = 0.1
epsilon_decay = 50000
warmup_steps = 1000
target_update_freq = 500

epsilon = epsilon_start
replay_buffer = deque(maxlen=100000)

# Tracking
episode_rewards = []
episode_wins = []
episode_lengths = []
eval_interval = 1000

print(f"\nTraining for {total_steps} steps...")
print(f"Learning rate: 0.001")
print(f"Gamma: 0.95")
print(f"Batch size: 32")
print(f"Warmup: {warmup_steps} steps")
print(f"Epsilon decay: {epsilon_decay} steps")
print("\nExpected improvement:")
print("  10k steps: ~5-10% win rate")
print("  25k steps: ~10-20% win rate")
print("  50k steps: ~20-30% win rate")
print("\n" + "-" * 80)

# Training loop
step = 0
episode = 0

obs, info = env.reset()
episode_reward = 0
episode_length = 0

while step < total_steps:
    # Epsilon-greedy action selection
    if random.random() < epsilon:
        legal_actions = np.where(info['action_mask'] == 1)[0]
        action = np.random.choice(legal_actions)
    else:
        with torch.no_grad():
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
            q_values = agent.online_net(obs_tensor).squeeze(0)
            q_values[info['action_mask'] == 0] = -float('inf')
            action = q_values.argmax().item()

    # Take action
    next_obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated

    # Store transition
    replay_buffer.append((obs, action, reward, next_obs, done))

    episode_reward += reward
    episode_length += 1
    step += 1

    # Train
    if len(replay_buffer) > warmup_steps and step % 1 == 0:
        # Sample batch
        batch = random.sample(replay_buffer, agent.batch_size)
        states = torch.FloatTensor([t[0] for t in batch])
        actions = torch.LongTensor([t[1] for t in batch])
        rewards = torch.FloatTensor([t[2] for t in batch])
        next_states = torch.FloatTensor([t[3] for t in batch])
        dones = torch.FloatTensor([t[4] for t in batch])

        # Compute Q-values
        q_values = agent.online_net(states).gather(1, actions.unsqueeze(1)).squeeze()

        # Compute targets (Double DQN)
        with torch.no_grad():
            # Select actions with online network
            next_q_online = agent.online_net(next_states)
            next_actions = next_q_online.argmax(1)

            # Evaluate actions with target network
            next_q_target = agent.target_net(next_states)
            next_q = next_q_target.gather(1, next_actions.unsqueeze(1)).squeeze()

            targets = rewards + agent.gamma * next_q * (1 - dones)

        # Update
        loss = torch.nn.functional.mse_loss(q_values, targets)
        agent.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(agent.online_net.parameters(), max_norm=1.0)
        agent.optimizer.step()

    # Update target network
    if step % target_update_freq == 0:
        agent.target_net.load_state_dict(agent.online_net.state_dict())

    # Decay epsilon
    epsilon = max(epsilon_end, epsilon_start - (step / epsilon_decay) * (epsilon_start - epsilon_end))

    # Episode end
    if done:
        episode_rewards.append(episode_reward)
        episode_wins.append(1 if env.won else 0)
        episode_lengths.append(episode_length)
        episode += 1

        # Reset
        obs, info = env.reset()
        episode_reward = 0
        episode_length = 0
    else:
        obs = next_obs

    # Evaluation
    if step % eval_interval == 0 and step > 0:
        # Quick eval
        eval_wins = 0
        eval_episodes = 20

        for _ in range(eval_episodes):
            eval_env = MinesweeperEnv(height=6, width=6, mine_density=0.15, seed=5000 + _)
            eval_obs, eval_info = eval_env.reset()
            eval_done = False

            while not eval_done:
                with torch.no_grad():
                    obs_tensor = torch.FloatTensor(eval_obs).unsqueeze(0)
                    q_values = agent.online_net(obs_tensor).squeeze(0)
                    q_values[eval_info['action_mask'] == 0] = -float('inf')
                    eval_action = q_values.argmax().item()

                eval_obs, eval_reward, eval_terminated, eval_truncated, eval_info = eval_env.step(eval_action)
                eval_done = eval_terminated or eval_truncated

            if eval_reward > 0:
                eval_wins += 1

        win_rate = eval_wins / eval_episodes * 100
        recent_rewards = episode_rewards[-100:] if len(episode_rewards) >= 100 else episode_rewards
        recent_lengths = episode_lengths[-100:] if len(episode_lengths) >= 100 else episode_lengths

        print(f"Step {step:6d} | "
              f"Win rate: {win_rate:5.1f}% | "
              f"Avg reward: {np.mean(recent_rewards):6.3f} | "
              f"Avg steps: {np.mean(recent_lengths):5.1f} | "
              f"Epsilon: {epsilon:.3f}")

print("\n" + "=" * 80)
print("TRAINING COMPLETE")
print("=" * 80)

# Final evaluation
print("\nFinal Evaluation (100 episodes)...")
final_wins = 0
final_episodes = 100

for i in range(final_episodes):
    eval_env = MinesweeperEnv(height=6, width=6, mine_density=0.15, seed=10000 + i)
    eval_obs, eval_info = eval_env.reset()
    eval_done = False

    while not eval_done:
        with torch.no_grad():
            obs_tensor = torch.FloatTensor(eval_obs).unsqueeze(0)
            q_values = agent.online_net(obs_tensor).squeeze(0)
            q_values[eval_info['action_mask'] == 0] = -float('inf')
            eval_action = q_values.argmax().item()

        eval_obs, eval_reward, eval_terminated, eval_truncated, eval_info = eval_env.step(eval_action)
        eval_done = eval_terminated or eval_truncated

    if eval_reward > 0:
        final_wins += 1

final_win_rate = final_wins / final_episodes * 100

print(f"\nFinal Win Rate: {final_win_rate:.1f}%")
print(f"Episodes trained: {episode}")
print(f"Steps trained: {total_steps}")

if final_win_rate >= 25:
    print("\n✓ SUCCESS! Win rate ≥25% - improvements working!")
elif final_win_rate >= 15:
    print("\n✓ GOOD! Win rate ≥15% - significant improvement!")
elif final_win_rate >= 10:
    print("\n⚠️  PARTIAL: Win rate ≥10% - learning but needs more time")
else:
    print(f"\n⚠️  ISSUE: Win rate only {final_win_rate:.1f}% - may need further tuning")

# Save model for comparison
torch.save({
    'online_net': agent.online_net.state_dict(),
    'target_net': agent.target_net.state_dict(),
    'final_win_rate': final_win_rate,
    'total_steps': total_steps
}, 'quick_test_model.pt')

print("\nModel saved to: quick_test_model.pt")
