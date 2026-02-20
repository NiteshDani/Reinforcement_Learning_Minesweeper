"""Double DQN agent implementation.

Same as DQN except for target computation:
- DQN: y = r + γ * max_a Q_target(s', a)
- DDQN: y = r + γ * Q_target(s', argmax_a Q_online(s', a))

This decoupling of action selection and evaluation reduces overestimation bias.
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Optional, Dict

from agents.dqn import DQNAgent


class DDQNAgent(DQNAgent):
    """Double DQN agent.

    Inherits from DQNAgent and only overrides the update() method
    to implement double Q-learning target computation.
    """

    def update(self) -> Optional[Dict[str, float]]:
        """Perform one gradient update step with Double Q-learning.

        Returns:
            Dictionary with training metrics, or None if not ready to train
        """
        # Check if ready to train
        if not self.replay_buffer.is_ready(self.warmup_steps):
            return None

        # Check training frequency
        if self.total_steps % self.train_freq != 0:
            return None

        # Sample batch from replay buffer
        batch = self.replay_buffer.sample(self.batch_size)

        # Compute Q-values for current states
        q_values = self.online_net(batch['obs'])  # (batch_size, n_actions)
        q_values = q_values.gather(1, batch['actions'].unsqueeze(1)).squeeze(1)  # (batch_size,)

        # Compute target Q-values (DDQN: use online for selection, target for evaluation)
        with torch.no_grad():
            # Use online network to select best actions
            next_q_values_online = self.online_net(batch['next_obs'])  # (batch_size, n_actions)

            # Apply action masking to online Q-values for selection
            next_q_values_online_masked = next_q_values_online.clone()
            next_q_values_online_masked[~batch['next_action_masks']] = -float('inf')

            # Select best actions using online network (DDQN difference from DQN)
            best_actions = next_q_values_online_masked.argmax(dim=1)  # (batch_size,)

            # Evaluate selected actions using target network
            next_q_values_target = self.target_net(batch['next_obs'])  # (batch_size, n_actions)
            next_q_values = next_q_values_target.gather(1, best_actions.unsqueeze(1)).squeeze(1)

            # DDQN target: r + gamma * Q_target(s', argmax_a Q_online(s', a))
            target_q_values = batch['rewards'] + self.gamma * (1 - batch['dones']) * next_q_values

        # Compute loss (MSE)
        loss = nn.functional.mse_loss(q_values, target_q_values)

        # Optimize
        self.optimizer.zero_grad()
        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.online_net.parameters(), self.grad_clip_norm)

        self.optimizer.step()

        # Update target network periodically
        if self.training_steps % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.online_net.state_dict())

        self.training_steps += 1

        # Return metrics
        metrics = {
            'loss': loss.item(),
            'q_mean': q_values.mean().item(),
            'q_std': q_values.std().item(),
            'target_q_mean': target_q_values.mean().item(),
            'epsilon': self.get_epsilon()
        }

        return metrics


if __name__ == '__main__':
    # Simple comparison test between DQN and DDQN
    print("Testing DDQN agent...")

    # Create DDQN agent
    agent = DDQNAgent(
        obs_shape=(6, 6, 11),
        n_actions=36,
        warmup_steps=100,
        device='cpu'
    )

    print(f"DDQN agent created with {agent.online_net.get_num_params():,} parameters")

    # Simulate some transitions
    for i in range(200):
        obs = np.random.randn(6, 6, 11).astype(np.float32)
        action_mask = np.random.rand(36) > 0.2

        # Select action
        action = agent.act(obs, action_mask)

        # Simulate transition
        next_obs = np.random.randn(6, 6, 11).astype(np.float32)
        reward = np.random.randn()
        done = np.random.rand() < 0.1
        next_action_mask = np.random.rand(36) > 0.2

        # Store transition
        agent.store_transition(obs, action, reward, next_obs, done, action_mask, next_action_mask)

        # Step
        agent.step()

        # Update
        metrics = agent.update()

        if metrics is not None and i % 50 == 0:
            print(f"Step {i}: loss={metrics['loss']:.4f}, "
                  f"q_mean={metrics['q_mean']:.4f}, "
                  f"epsilon={metrics['epsilon']:.4f}")

    print("\nDDQN test passed!")
