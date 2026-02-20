"""DQN agent implementation following SRS specification.

Hyperparameters from Mnih et al. (2015):
- RMSProp optimizer (lr=2.5e-4)
- Discount factor γ=0.99
- Batch size=64
- Buffer size=200k
- Target network sync every 1000 steps
- Epsilon-greedy with linear decay
- Gradient clipping norm=10.0
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Optional, Dict, Any, Tuple
from pathlib import Path

from agents.network import MinesweeperCNN, DuelingDQNNetwork
from agents.replay_buffer import ReplayBuffer


class DQNAgent:
    """Unified Deep Q-Network agent supporting all 4 algorithm variants.

    Supports:
    - DQN: Standard network + standard targets
    - DDQN: Standard network + double Q-learning (use DDQNAgent subclass)
    - Dueling DQN: Dueling network + standard targets
    - Dueling DDQN: Dueling network + double targets (use DDQNAgent subclass)

    Implements:
    - Target network for stable Q-value targets
    - Experience replay
    - Epsilon-greedy exploration with linear decay
    - Action masking in both selection and target computation
    """

    def __init__(
        self,
        obs_shape: Tuple[int, int, int] = (6, 6, 11),
        n_actions: int = 36,
        gamma: float = 0.99,
        lr: float = 2.5e-4,
        batch_size: int = 64,
        buffer_size: int = 200000,
        target_update_freq: int = 1000,
        grad_clip_norm: float = 10.0,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay_steps: int = 200000,
        warmup_steps: int = 5000,
        train_freq: int = 1,
        device: str = 'cpu',
        seed: Optional[int] = None,
        network_class: Optional[type] = None
    ):
        """Initialize DQN agent.

        Args:
            obs_shape: Shape of observations (H, W, C)
            n_actions: Number of actions
            gamma: Discount factor
            lr: Learning rate for RMSProp
            batch_size: Mini-batch size for training
            buffer_size: Replay buffer capacity
            target_update_freq: Frequency of target network updates (in steps)
            grad_clip_norm: Gradient clipping norm
            epsilon_start: Initial epsilon for exploration
            epsilon_end: Final epsilon
            epsilon_decay_steps: Steps to linearly decay epsilon
            warmup_steps: Steps before training starts
            train_freq: Training frequency (update every N steps)
            device: Device for computation ('cpu' or 'cuda')
            seed: Random seed
            network_class: Network architecture class (MinesweeperCNN or DuelingDQNNetwork)
                          If None, defaults to MinesweeperCNN
        """
        self.obs_shape = obs_shape
        self.n_actions = n_actions
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.grad_clip_norm = grad_clip_norm
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay_steps = epsilon_decay_steps
        self.warmup_steps = warmup_steps
        self.train_freq = train_freq
        self.device = device
        self.network_class = network_class if network_class is not None else MinesweeperCNN

        # Set random seed
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)

        # Create networks
        height, width, in_channels = obs_shape
        self.online_net = self.network_class(height=height, width=width, in_channels=in_channels).to(device)
        self.target_net = self.network_class(height=height, width=width, in_channels=in_channels).to(device)

        # Initialize target network with online network weights
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()  # Target network is always in eval mode

        # Optimizer (RMSProp as specified in SRS)
        self.optimizer = optim.RMSprop(self.online_net.parameters(), lr=lr)

        # Replay buffer
        self.replay_buffer = ReplayBuffer(capacity=buffer_size, obs_shape=obs_shape, device=device)

        # Training state
        self.total_steps = 0
        self.training_steps = 0
        self.episode_count = 0

    def get_epsilon(self) -> float:
        """Get current epsilon value with linear decay.

        Returns:
            Current epsilon value
        """
        if self.total_steps < self.warmup_steps:
            return self.epsilon_start

        # Linear decay from epsilon_start to epsilon_end over epsilon_decay_steps
        progress = min(1.0, (self.total_steps - self.warmup_steps) / self.epsilon_decay_steps)
        epsilon = self.epsilon_start - progress * (self.epsilon_start - self.epsilon_end)
        return max(epsilon, self.epsilon_end)

    def act(
        self,
        obs: np.ndarray,
        action_mask: np.ndarray,
        epsilon: Optional[float] = None
    ) -> int:
        """Select action using epsilon-greedy policy with action masking.

        Args:
            obs: Current observation
            action_mask: Binary mask of valid actions (1=valid, 0=invalid)
            epsilon: Exploration rate (if None, use current epsilon)

        Returns:
            Selected action
        """
        if epsilon is None:
            epsilon = self.get_epsilon()

        # Epsilon-greedy
        if np.random.rand() < epsilon:
            # Random action from valid actions
            valid_actions = np.where(action_mask)[0]
            if len(valid_actions) == 0:
                # No valid actions (shouldn't happen in well-formed env)
                return 0
            return np.random.choice(valid_actions)
        else:
            # Greedy action with Q-network
            with torch.no_grad():
                obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
                q_values = self.online_net(obs_tensor).squeeze(0)  # Remove batch dim

                # Apply action masking (set invalid actions to -inf)
                mask_tensor = torch.as_tensor(action_mask, dtype=torch.bool, device=self.device)
                q_values = q_values.clone()  # Don't modify original
                q_values[~mask_tensor] = -float('inf')

                action = q_values.argmax().item()
                return action

    def store_transition(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        action_mask: np.ndarray,
        next_action_mask: np.ndarray
    ):
        """Store a transition in replay buffer.

        Args:
            obs: Current observation
            action: Action taken
            reward: Reward received
            next_obs: Next observation
            done: Whether episode terminated
            action_mask: Valid actions at current state
            next_action_mask: Valid actions at next state
        """
        self.replay_buffer.push(
            obs=obs,
            action=action,
            reward=reward,
            next_obs=next_obs,
            done=done,
            action_mask=action_mask,
            next_action_mask=next_action_mask
        )

    def update(self) -> Optional[Dict[str, float]]:
        """Perform one gradient update step.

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

        # Compute target Q-values (DQN: use target network for both selection and evaluation)
        with torch.no_grad():
            next_q_values = self.target_net(batch['next_obs'])  # (batch_size, n_actions)

            # Apply action masking to next Q-values
            next_q_values_masked = next_q_values.clone()
            next_q_values_masked[~batch['next_action_masks']] = -float('inf')

            # DQN target: r + gamma * max_a Q_target(s', a)
            next_q_max = next_q_values_masked.max(dim=1)[0]  # (batch_size,)

            # Handle terminal states
            target_q_values = batch['rewards'] + self.gamma * (1 - batch['dones']) * next_q_max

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

    def step(self):
        """Increment step counter."""
        self.total_steps += 1

    def save(self, path: str):
        """Save agent checkpoint.

        Args:
            path: Path to save checkpoint
        """
        checkpoint = {
            'online_net': self.online_net.state_dict(),
            'target_net': self.target_net.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'total_steps': self.total_steps,
            'training_steps': self.training_steps,
            'episode_count': self.episode_count,
            'config': {
                'obs_shape': self.obs_shape,
                'n_actions': self.n_actions,
                'gamma': self.gamma,
                'batch_size': self.batch_size,
                'target_update_freq': self.target_update_freq,
                'grad_clip_norm': self.grad_clip_norm,
                'epsilon_start': self.epsilon_start,
                'epsilon_end': self.epsilon_end,
                'epsilon_decay_steps': self.epsilon_decay_steps,
                'warmup_steps': self.warmup_steps,
                'train_freq': self.train_freq
            }
        }

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint, path)

    def load(self, path: str):
        """Load agent checkpoint.

        Args:
            path: Path to load checkpoint from
        """
        checkpoint = torch.load(path, map_location=self.device)

        self.online_net.load_state_dict(checkpoint['online_net'])
        self.target_net.load_state_dict(checkpoint['target_net'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.total_steps = checkpoint['total_steps']
        self.training_steps = checkpoint['training_steps']
        self.episode_count = checkpoint['episode_count']

    def get_statistics(self) -> Dict[str, Any]:
        """Get agent statistics.

        Returns:
            Dictionary with agent statistics
        """
        buffer_stats = self.replay_buffer.get_statistics()

        return {
            'total_steps': self.total_steps,
            'training_steps': self.training_steps,
            'episode_count': self.episode_count,
            'epsilon': self.get_epsilon(),
            'buffer_size': len(self.replay_buffer),
            'buffer_stats': buffer_stats,
            'network_params': self.online_net.get_num_params()
        }
