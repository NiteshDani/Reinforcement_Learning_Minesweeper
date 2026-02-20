"""Replay buffer for experience replay in DQN/DDQN.

Stores transitions (obs, action, reward, next_obs, done, action_mask, next_action_mask)
and provides uniform sampling for training.
"""

import numpy as np
from typing import Dict, Tuple, Optional
import torch


class ReplayBuffer:
    """Uniform random sampling replay buffer.

    Stores transitions and provides mini-batch sampling for off-policy learning.
    """

    def __init__(
        self,
        capacity: int,
        obs_shape: Tuple[int, ...],
        device: str = 'cpu'
    ):
        """Initialize replay buffer.

        Args:
            capacity: Maximum number of transitions to store
            obs_shape: Shape of observations (H, W, C)
            device: Device for torch tensors ('cpu' or 'cuda')
        """
        self.capacity = capacity
        self.obs_shape = obs_shape
        self.device = device
        self.pos = 0
        self.size = 0

        # Pre-allocate arrays for efficiency
        self.obs = np.zeros((capacity, *obs_shape), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_obs = np.zeros((capacity, *obs_shape), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)

        # Store action masks for both current and next states
        # Assumes action space size is H * W
        action_space_size = obs_shape[0] * obs_shape[1]
        self.action_masks = np.zeros((capacity, action_space_size), dtype=bool)
        self.next_action_masks = np.zeros((capacity, action_space_size), dtype=bool)

    def push(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        action_mask: np.ndarray,
        next_action_mask: np.ndarray
    ):
        """Add a transition to the buffer.

        Args:
            obs: Current observation
            action: Action taken
            reward: Reward received
            next_obs: Next observation
            done: Whether episode terminated
            action_mask: Valid actions at current state
            next_action_mask: Valid actions at next state
        """
        self.obs[self.pos] = obs
        self.actions[self.pos] = action
        self.rewards[self.pos] = reward
        self.next_obs[self.pos] = next_obs
        self.dones[self.pos] = float(done)
        self.action_masks[self.pos] = action_mask
        self.next_action_masks[self.pos] = next_action_mask

        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> Dict[str, torch.Tensor]:
        """Sample a random batch of transitions.

        Args:
            batch_size: Number of transitions to sample

        Returns:
            Dictionary containing batched transitions as torch tensors
        """
        # Sample random indices
        indices = np.random.randint(0, self.size, size=batch_size)

        # Gather samples
        batch = {
            'obs': torch.as_tensor(self.obs[indices], device=self.device),
            'actions': torch.as_tensor(self.actions[indices], device=self.device),
            'rewards': torch.as_tensor(self.rewards[indices], device=self.device),
            'next_obs': torch.as_tensor(self.next_obs[indices], device=self.device),
            'dones': torch.as_tensor(self.dones[indices], device=self.device),
            'action_masks': torch.as_tensor(self.action_masks[indices], device=self.device),
            'next_action_masks': torch.as_tensor(self.next_action_masks[indices], device=self.device)
        }

        return batch

    def __len__(self) -> int:
        """Return current buffer size."""
        return self.size

    def is_ready(self, min_size: int) -> bool:
        """Check if buffer has enough samples.

        Args:
            min_size: Minimum number of samples required

        Returns:
            True if buffer has at least min_size samples
        """
        return self.size >= min_size

    def clear(self):
        """Clear the buffer."""
        self.pos = 0
        self.size = 0

    def save(self, path: str):
        """Save buffer to disk.

        Args:
            path: Path to save buffer
        """
        np.savez_compressed(
            path,
            obs=self.obs[:self.size],
            actions=self.actions[:self.size],
            rewards=self.rewards[:self.size],
            next_obs=self.next_obs[:self.size],
            dones=self.dones[:self.size],
            action_masks=self.action_masks[:self.size],
            next_action_masks=self.next_action_masks[:self.size],
            pos=self.pos,
            size=self.size
        )

    def load(self, path: str):
        """Load buffer from disk.

        Args:
            path: Path to load buffer from
        """
        data = np.load(path)

        size = data['size']
        self.obs[:size] = data['obs']
        self.actions[:size] = data['actions']
        self.rewards[:size] = data['rewards']
        self.next_obs[:size] = data['next_obs']
        self.dones[:size] = data['dones']
        self.action_masks[:size] = data['action_masks']
        self.next_action_masks[:size] = data['next_action_masks']

        self.pos = int(data['pos'])
        self.size = size

    def get_statistics(self) -> Dict[str, float]:
        """Get buffer statistics.

        Returns:
            Dictionary with buffer statistics
        """
        if self.size == 0:
            return {
                'size': 0,
                'capacity': self.capacity,
                'mean_reward': 0.0,
                'std_reward': 0.0,
                'done_rate': 0.0
            }

        return {
            'size': self.size,
            'capacity': self.capacity,
            'utilization': self.size / self.capacity,
            'mean_reward': float(np.mean(self.rewards[:self.size])),
            'std_reward': float(np.std(self.rewards[:self.size])),
            'min_reward': float(np.min(self.rewards[:self.size])),
            'max_reward': float(np.max(self.rewards[:self.size])),
            'done_rate': float(np.mean(self.dones[:self.size]))
        }


if __name__ == '__main__':
    # Test the replay buffer
    print("Testing ReplayBuffer...")

    # Create buffer
    buffer = ReplayBuffer(capacity=1000, obs_shape=(6, 6, 11), device='cpu')
    print(f"Buffer created with capacity {buffer.capacity}")

    # Add some transitions
    for i in range(100):
        obs = np.random.randn(6, 6, 11).astype(np.float32)
        action = np.random.randint(0, 36)
        reward = np.random.randn()
        next_obs = np.random.randn(6, 6, 11).astype(np.float32)
        done = np.random.rand() < 0.1
        action_mask = np.random.rand(36) > 0.2
        next_action_mask = np.random.rand(36) > 0.2

        buffer.push(obs, action, reward, next_obs, done, action_mask, next_action_mask)

    print(f"Added 100 transitions, buffer size: {len(buffer)}")

    # Sample a batch
    batch = buffer.sample(batch_size=32)
    print(f"\nSampled batch:")
    for key, value in batch.items():
        print(f"  {key}: shape={value.shape}, dtype={value.dtype}")

    # Test statistics
    stats = buffer.get_statistics()
    print(f"\nBuffer statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value:.4f}" if isinstance(value, float) else f"  {key}: {value}")

    # Test save/load
    import tempfile
    import os

    with tempfile.TemporaryDirectory() as tmpdir:
        save_path = os.path.join(tmpdir, 'buffer.npz')
        buffer.save(save_path)
        print(f"\nSaved buffer to {save_path}")

        # Create new buffer and load
        new_buffer = ReplayBuffer(capacity=1000, obs_shape=(6, 6, 11), device='cpu')
        new_buffer.load(save_path)
        print(f"Loaded buffer, size: {len(new_buffer)}")

        assert len(new_buffer) == len(buffer), "Buffer size mismatch after load"
        print("Save/load test passed!")

    print("\nAll tests passed!")
