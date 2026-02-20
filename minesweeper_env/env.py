"""Minesweeper environment compatible with Gymnasium API.

State representation:
    - H×W×11 channels:
        - Rewards:
    - Stepping on a mine: -5.0 (episode terminates)
    - Winning (all non-mine cells revealed): +10.0 (episode terminates)
    - Running out of steps without solving: -1.0 (episode truncated)
    - Safe moves: +0.1 × (number of newly opened cells, including cascade)


Actions:
    - Discrete action space of size H×W
    - Action i opens cell at position (i // W, i % W)

Rewards:
    - Terminal only:
        - -1 if mine hit
        - +1 if game won (all non-mine cells revealed)
        - 0 otherwise

Features:
    - Action masking (illegal moves on already open cells)
    - Cascade reveal (standard Minesweeper behavior)
    - Configurable grid size and mine density
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Tuple, Optional, Dict, Any


class MinesweeperEnv(gym.Env):
    """Minesweeper environment for reinforcement learning."""

    metadata = {'render_modes': ['human', 'rgb_array']}

    def __init__(
        self,
        height: int = 6,
        width: int = 6,
        mine_density: float = 0.15,
        max_steps: Optional[int] = None,
        render_mode: Optional[str] = None,
        seed: Optional[int] = None
    ):
        """Initialize Minesweeper environment.

        Args:
            height: Grid height
            width: Grid width
            mine_density: Fraction of cells that are mines (0 to 1)
            max_steps: Maximum steps per episode (default: 5 * H * W)
            render_mode: Rendering mode ('human' or 'rgb_array')
            seed: Random seed for reproducibility
        """
        super().__init__()

        self.height = height
        self.width = width
        self.mine_density = mine_density
        self.render_mode = render_mode
        self.n_cells = height * width
        self.n_mines = max(1, int(self.n_cells * mine_density))
        self.max_steps = max_steps if max_steps is not None else (5 * height * width)

        # Action space: discrete, one action per cell
        self.action_space = spaces.Discrete(self.n_cells)

        # Observation space: H×W×11 channels
        # Channel 0: is_open, Channel 1: is_flag, Channels 2-10: neighbor count (one-hot 0-8)
        self.observation_space = spaces.Box(
            low=0,
            high=1,
            shape=(height, width, 11),
            dtype=np.float32
        )

        # Initialize random number generator
        self._np_random = None
        if seed is not None:
            self.seed(seed)

        # Game state
        self.mine_grid = None  # Boolean array: True = mine
        self.neighbor_counts = None  # Integer array: number of adjacent mines
        self.is_open = None  # Boolean array: True = revealed
        self.is_flag = None  # Boolean array: True = flagged (not used in current MVP)
        self.game_over = False
        self.won = False
        self.total_steps = 0

    def seed(self, seed: Optional[int] = None):
        """Set random seed."""
        self._np_random = np.random.RandomState(seed)
        return [seed]

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset the environment to initial state.

        Args:
            seed: Random seed
            options: Additional options (unused)

        Returns:
            observation: Initial observation
            info: Additional information
        """
        super().reset(seed=seed)

        if seed is not None:
            self.seed(seed)

        # Initialize grids
        self.is_open = np.zeros((self.height, self.width), dtype=bool)
        self.is_flag = np.zeros((self.height, self.width), dtype=bool)
        self.game_over = False
        self.won = False
        self.total_steps = 0

        # Generate mine positions
        self._generate_mines()

        # Calculate neighbor counts
        self._calculate_neighbors()

        observation = self._get_observation()
        info = self._get_info()

        return observation, info

    def _generate_mines(self):
        """Generate mine positions randomly."""
        if self._np_random is None:
            self._np_random = np.random.RandomState()

        # Create flat array and randomly select mine positions
        self.mine_grid = np.zeros(self.n_cells, dtype=bool)
        mine_indices = self._np_random.choice(
            self.n_cells,
            size=self.n_mines,
            replace=False
        )
        self.mine_grid[mine_indices] = True
        self.mine_grid = self.mine_grid.reshape(self.height, self.width)

    def _calculate_neighbors(self):
        """Calculate number of adjacent mines for each cell."""
        self.neighbor_counts = np.zeros((self.height, self.width), dtype=np.int32)

        # Directions: 8 neighbors (N, NE, E, SE, S, SW, W, NW)
        directions = [
            (-1, -1), (-1, 0), (-1, 1),
            (0, -1),           (0, 1),
            (1, -1),  (1, 0),  (1, 1)
        ]

        for i in range(self.height):
            for j in range(self.width):
                if self.mine_grid[i, j]:
                    continue  # Mines don't need neighbor counts

                count = 0
                for di, dj in directions:
                    ni, nj = i + di, j + dj
                    if 0 <= ni < self.height and 0 <= nj < self.width:
                        if self.mine_grid[ni, nj]:
                            count += 1

                self.neighbor_counts[i, j] = count

    def _get_observation(self) -> np.ndarray:
        """Construct observation from current state.

        Returns:
            observation: H×W×11 array with channels:
                - Channel 0: is_open
                - Channel 1: is_flag
                - Channels 2-10: One-hot neighbor count (0-8)
        """
        obs = np.zeros((self.height, self.width, 11), dtype=np.float32)

        # Channel 0: is_open
        obs[:, :, 0] = self.is_open.astype(np.float32)

        # Channel 1: is_flag
        obs[:, :, 1] = self.is_flag.astype(np.float32)

        # Channels 2-10: One-hot encoding of neighbor count (0-8)
        for i in range(self.height):
            for j in range(self.width):
                if self.is_open[i, j] and not self.mine_grid[i, j]:
                    # One-hot encode the neighbor count
                    neighbor_count = self.neighbor_counts[i, j]
                    obs[i, j, 2 + neighbor_count] = 1.0

        return obs

    def _get_info(self) -> Dict[str, Any]:
        """Get additional information.

        Returns:
            info: Dictionary with action mask and game state
        """
        return {
            'action_mask': self.get_action_mask(),
            'game_over': self.game_over,
            'won': self.won,
            'total_steps': self.total_steps,
            'cells_opened': np.sum(self.is_open),
            'cells_remaining': np.sum(~self.is_open & ~self.mine_grid)
        }

    def get_action_mask(self) -> np.ndarray:
        """Get mask of valid actions.

        Returns:
            mask: Boolean array of shape (n_cells,) where True = valid action
        """
        # Can only open cells that are not already open
        mask = ~self.is_open.flatten()
        return mask

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Execute one step in the environment.

        Args:
            action: Action index (0 to H*W-1)

        Returns:
            observation: New observation
            reward: Reward for this step
            terminated: Whether episode ended (mine hit or won)
            truncated: Whether episode was truncated due to max_steps
            info: Additional information
        """
        if self.game_over:
            # Episode already ended, return current state
            return self._get_observation(), 0.0, True, False, self._get_info()

        # Convert action to grid coordinates
        row = action // self.width
        col = action % self.width

        # Check if action is valid (not already open)
        if self.is_open[row, col]:
            # Invalid action: already open, give small penalty and continue
            # Note: In production, agents should use action masking to avoid this
            return self._get_observation(), 0.0, False, False, self._get_info()

        self.total_steps += 1

        # Track cells opened before this action (for reward shaping)
        cells_before = np.sum(self.is_open)

        # Open the cell
        self._reveal_cell(row, col)

        # Calculate how many cells were opened (including cascade)
        # Calculate how many cells were opened (including cascade)
        cells_after = np.sum(self.is_open)
        cells_opened = cells_after - cells_before

        # Check if mine was hit
        if self.mine_grid[row, col]:
            # Stepping on a mine: clearly bad
            self.game_over = True
            self.won = False
            reward = -5.0
            terminated = True
            truncated = False

        else:
            # Check if game is won (all non-mine cells revealed)
            non_mine_cells = ~self.mine_grid
            if np.all(self.is_open[non_mine_cells]):
                # Strong positive signal for actually solving the board
                self.game_over = True
                self.won = True
                reward = 10.0
                terminated = True
                truncated = False

            else:
                # Check if max steps reached without solving – treat as failure
                if self.total_steps >= self.max_steps:
                    self.game_over = True
                    reward = -1.0
                    terminated = False
                    truncated = True

                else:
                    # Gentle reward shaping: small bonus for opening safe cells
                    # (original was 0.1 before it was boosted to 1.0)
                    reward = 0.1 * float(cells_opened)
                    terminated = False
                    truncated = False

        observation = self._get_observation()
        info = self._get_info()

        return observation, reward, terminated, truncated, info

    def _reveal_cell(self, row: int, col: int):
        """Reveal a cell and cascade if it has no neighboring mines.

        Args:
            row: Row index
            col: Column index
        """
        # Check bounds
        if row < 0 or row >= self.height or col < 0 or col >= self.width:
            return

        # Already open or is a mine
        if self.is_open[row, col]:
            return

        # Open the cell
        self.is_open[row, col] = True

        # If cell has no neighboring mines and is not a mine, cascade reveal
        if self.neighbor_counts[row, col] == 0 and not self.mine_grid[row, col]:
            # Recursively reveal all 8 neighbors
            directions = [
                (-1, -1), (-1, 0), (-1, 1),
                (0, -1),           (0, 1),
                (1, -1),  (1, 0),  (1, 1)
            ]

            for di, dj in directions:
                ni, nj = row + di, col + dj
                if 0 <= ni < self.height and 0 <= nj < self.width:
                    if not self.is_open[ni, nj]:
                        self._reveal_cell(ni, nj)

    def render(self):
        """Render the current state of the environment.

        Returns:
            Rendered output (print to console or RGB array)
        """
        if self.render_mode is None:
            return

        if self.render_mode == 'human':
            self._render_human()
        elif self.render_mode == 'rgb_array':
            return self._render_rgb_array()

    def _render_human(self):
        """Render environment to console."""
        print("\n" + "=" * (self.width * 4 + 1))

        for i in range(self.height):
            row_str = "|"
            for j in range(self.width):
                if self.is_open[i, j]:
                    if self.mine_grid[i, j]:
                        cell = " * "  # Mine
                    else:
                        count = self.neighbor_counts[i, j]
                        cell = f" {count} " if count > 0 else "   "
                else:
                    cell = " . "  # Unopened
                row_str += cell + "|"
            print(row_str)

        print("=" * (self.width * 4 + 1))

        if self.game_over:
            if self.won:
                print("🎉 YOU WON! 🎉")
            else:
                print("💥 GAME OVER - Mine hit! 💥")
        print(f"Steps: {self.total_steps}, Cells opened: {np.sum(self.is_open)}/{self.n_cells - self.n_mines}\n")

    def _render_rgb_array(self) -> np.ndarray:
        """Render environment as RGB array.

        Returns:
            RGB array of shape (H*scale, W*scale, 3)
        """
        # Simple rendering: each cell is 32x32 pixels
        cell_size = 32
        img = np.ones((self.height * cell_size, self.width * cell_size, 3), dtype=np.uint8) * 255

        # Colors
        UNOPENED = np.array([192, 192, 192], dtype=np.uint8)  # Gray
        OPENED = np.array([255, 255, 255], dtype=np.uint8)    # White
        MINE = np.array([255, 0, 0], dtype=np.uint8)          # Red

        for i in range(self.height):
            for j in range(self.width):
                y_start = i * cell_size
                y_end = (i + 1) * cell_size
                x_start = j * cell_size
                x_end = (j + 1) * cell_size

                if self.is_open[i, j]:
                    if self.mine_grid[i, j]:
                        img[y_start:y_end, x_start:x_end] = MINE
                    else:
                        img[y_start:y_end, x_start:x_end] = OPENED
                else:
                    img[y_start:y_end, x_start:x_end] = UNOPENED

        return img

    def close(self):
        """Clean up resources."""
        pass
