"""Neural network architectures for DQN/DDQN agents.

Architecture follows SRS specification:
- 3 convolutional layers with 3×3 kernels
- 2 fully-connected layers
- Output layer produces Q-values for each action
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class MinesweeperCNN(nn.Module):
    """CNN for Minesweeper Q-value estimation.

    Architecture:
        Conv1: 32 filters, 3×3, stride=1, padding=1, ReLU
        Conv2: 64 filters, 3×3, stride=1, padding=1, ReLU
        Conv3: 64 filters, 3×3, stride=1, padding=1, ReLU
        Flatten
        FC1: (H × W × 64) → 256, ReLU
        FC2: 256 → 256, ReLU
        Output: 256 → (H × W) Q-values
    """

    def __init__(self, height: int = 6, width: int = 6, in_channels: int = 11):
        """Initialize CNN.

        Args:
            height: Grid height
            width: Grid width
            in_channels: Number of input channels (11 for Minesweeper observation)
        """
        super().__init__()

        self.height = height
        self.width = width
        self.in_channels = in_channels
        self.n_actions = height * width

        # Convolutional layers
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)

        # Calculate flattened size after convolutions
        # With padding=1 and stride=1, spatial dimensions are preserved
        self.flatten_size = height * width * 64

        # Fully connected layers
        self.fc1 = nn.Linear(self.flatten_size, 256)
        self.fc2 = nn.Linear(256, 256)
        self.output = nn.Linear(256, self.n_actions)

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize network weights using He initialization."""
        for module in self.modules():
            if isinstance(module, nn.Conv2d) or isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape (batch, H, W, C) or (batch, C, H, W)

        Returns:
            Q-values of shape (batch, n_actions)
        """
        # Handle both NHWC and NCHW formats
        if x.dim() == 4:
            if x.shape[-1] == self.in_channels:
                # Convert from NHWC to NCHW
                x = x.permute(0, 3, 1, 2)
        elif x.dim() == 3:
            # Single observation: (H, W, C) -> (1, C, H, W)
            if x.shape[-1] == self.in_channels:
                x = x.permute(2, 0, 1).unsqueeze(0)
            else:
                x = x.unsqueeze(0)

        # Convolutional layers with ReLU activation
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))

        # Flatten (use reshape for non-contiguous tensors)
        x = x.reshape(x.size(0), -1)

        # Fully connected layers
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))

        # Output Q-values
        q_values = self.output(x)

        return q_values

    def get_num_params(self) -> int:
        """Get total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class DuelingDQNNetwork(nn.Module):
    """Dueling DQN network with separate value and advantage streams.

    Architecture (Wang et al. 2015):
        [Same conv layers as MinesweeperCNN]
        [Same FC1 and FC2 as MinesweeperCNN]

        Split into two streams:
        - Value stream: FC 256 → 1 (scalar V(s))
        - Advantage stream: FC 256 → num_actions (A(s,a) per action)

        Combining formula:
            Q(s,a) = V(s) + [A(s,a) - mean(A(s,·))]

        The mean subtraction ensures identifiability: forces the advantage
        function to have zero mean, making value and advantage separable.
    """

    def __init__(self, height: int = 6, width: int = 6, in_channels: int = 11):
        """Initialize Dueling DQN network.

        Args:
            height: Grid height
            width: Grid width
            in_channels: Number of input channels (11 for Minesweeper observation)
        """
        super().__init__()

        self.height = height
        self.width = width
        self.in_channels = in_channels
        self.n_actions = height * width

        # Shared convolutional layers (same as standard DQN)
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)

        # Calculate flattened size
        self.flatten_size = height * width * 64

        # Shared fully connected layers
        self.fc1 = nn.Linear(self.flatten_size, 256)
        self.fc2 = nn.Linear(256, 256)

        # Dueling streams
        self.value_stream = nn.Linear(256, 1)  # State value V(s)
        self.advantage_stream = nn.Linear(256, self.n_actions)  # Advantage A(s,a)

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize network weights using He initialization."""
        for module in self.modules():
            if isinstance(module, nn.Conv2d) or isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through dueling architecture.

        Args:
            x: Input tensor of shape (batch, H, W, C) or (batch, C, H, W)

        Returns:
            Q-values of shape (batch, n_actions)
        """
        # Handle both NHWC and NCHW formats
        if x.dim() == 4:
            if x.shape[-1] == self.in_channels:
                # Convert from NHWC to NCHW
                x = x.permute(0, 3, 1, 2)
        elif x.dim() == 3:
            # Single observation: (H, W, C) -> (1, C, H, W)
            if x.shape[-1] == self.in_channels:
                x = x.permute(2, 0, 1).unsqueeze(0)
            else:
                x = x.unsqueeze(0)

        # Shared convolutional feature extraction
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))

        # Flatten
        x = x.reshape(x.size(0), -1)

        # Shared fully connected layers
        features = F.relu(self.fc1(x))
        features = F.relu(self.fc2(features))

        # Dueling streams
        value = self.value_stream(features)  # (batch, 1)
        advantage = self.advantage_stream(features)  # (batch, n_actions)

        # Combine using mean subtraction for identifiability
        # Q(s,a) = V(s) + [A(s,a) - mean(A(s,·))]
        q_values = value + (advantage - advantage.mean(dim=1, keepdim=True))

        return q_values

    def get_num_params(self) -> int:
        """Get total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def create_network(height: int = 6, width: int = 6, in_channels: int = 11,
                   dueling: bool = False) -> nn.Module:
    """Factory function to create a network.

    Args:
        height: Grid height
        width: Grid width
        in_channels: Number of input channels
        dueling: If True, create DuelingDQNNetwork; otherwise MinesweeperCNN

    Returns:
        Initialized network (standard or dueling)
    """
    if dueling:
        return DuelingDQNNetwork(height=height, width=width, in_channels=in_channels)
    else:
        return MinesweeperCNN(height=height, width=width, in_channels=in_channels)


if __name__ == '__main__':
    # Test the networks
    import numpy as np

    print("="*60)
    print("Testing Standard DQN Network")
    print("="*60)

    # Create standard network
    net = MinesweeperCNN(height=6, width=6, in_channels=11)
    print(f"Standard network created with {net.get_num_params():,} parameters")

    # Test forward pass with single observation
    obs = torch.randn(6, 6, 11)
    q_values = net(obs)
    print(f"Single obs shape: {obs.shape} -> Q-values shape: {q_values.shape}")
    assert q_values.shape == (1, 36), f"Expected (1, 36), got {q_values.shape}"

    # Test forward pass with batch
    batch_obs = torch.randn(32, 6, 6, 11)
    q_values_batch = net(batch_obs)
    print(f"Batch obs shape: {batch_obs.shape} -> Q-values shape: {q_values_batch.shape}")
    assert q_values_batch.shape == (32, 36), f"Expected (32, 36), got {q_values_batch.shape}"

    print("\n" + "="*60)
    print("Testing Dueling DQN Network")
    print("="*60)

    # Create dueling network
    dueling_net = DuelingDQNNetwork(height=6, width=6, in_channels=11)
    print(f"Dueling network created with {dueling_net.get_num_params():,} parameters")

    # Test forward pass
    q_values_dueling = dueling_net(obs)
    print(f"Single obs shape: {obs.shape} -> Q-values shape: {q_values_dueling.shape}")
    assert q_values_dueling.shape == (1, 36), f"Expected (1, 36), got {q_values_dueling.shape}"

    # Test batch
    q_values_dueling_batch = dueling_net(batch_obs)
    print(f"Batch obs shape: {batch_obs.shape} -> Q-values shape: {q_values_dueling_batch.shape}")
    assert q_values_dueling_batch.shape == (32, 36), f"Expected (32, 36), got {q_values_dueling_batch.shape}"

    # Verify dueling property: advantages should have zero mean
    with torch.no_grad():
        features = F.relu(dueling_net.fc1(dueling_net.conv3(F.relu(dueling_net.conv2(F.relu(dueling_net.conv1(
            batch_obs.permute(0, 3, 1, 2)))))).reshape(32, -1)))
        features = F.relu(dueling_net.fc2(features))
        advantages = dueling_net.advantage_stream(features)
        mean_advantage = advantages.mean(dim=1)
        print(f"\nAdvantage mean check: {mean_advantage.abs().mean().item():.6f} (should be close to 0)")

    print("\n" + "="*60)
    print("Testing Factory Function")
    print("="*60)

    # Test factory function
    standard_net = create_network(dueling=False)
    dueling_net_factory = create_network(dueling=True)
    print(f"Standard network: {standard_net.get_num_params():,} params")
    print(f"Dueling network: {dueling_net_factory.get_num_params():,} params")

    print("\n" + "="*60)
    print("All tests passed!")
    print("="*60)

    # Print architectures
    print("\nStandard DQN Architecture:")
    print(net)
    print("\nDueling DQN Architecture:")
    print(dueling_net)
