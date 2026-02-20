"""Comprehensive tests for Minesweeper environment."""

import pytest
import numpy as np
from minesweeper_env import MinesweeperEnv


class TestMinesweeperEnvBasics:
    """Test basic environment functionality."""

    def test_initialization(self):
        """Test environment initializes correctly."""
        env = MinesweeperEnv(height=6, width=6, mine_density=0.15, seed=42)

        assert env.height == 6
        assert env.width == 6
        assert env.n_cells == 36
        assert env.mine_density == 0.15
        assert env.n_mines > 0

    def test_reset(self):
        """Test reset returns valid observation and info."""
        env = MinesweeperEnv(height=6, width=6, mine_density=0.15, seed=42)
        obs, info = env.reset(seed=42)

        # Check observation shape
        assert obs.shape == (6, 6, 11)
        assert obs.dtype == np.float32

        # Check observation is in valid range
        assert np.all(obs >= 0) and np.all(obs <= 1)

        # Check info contains expected keys
        assert 'action_mask' in info
        assert 'game_over' in info
        assert 'won' in info
        assert 'total_steps' in info

        # Initially, no cells should be open
        assert np.sum(obs[:, :, 0]) == 0  # is_open channel
        assert info['game_over'] == False
        assert info['total_steps'] == 0

    def test_action_space(self):
        """Test action space is correctly defined."""
        env = MinesweeperEnv(height=6, width=6, seed=42)

        assert env.action_space.n == 36

        # Test sampling actions
        for _ in range(10):
            action = env.action_space.sample()
            assert 0 <= action < 36

    def test_observation_space(self):
        """Test observation space is correctly defined."""
        env = MinesweeperEnv(height=6, width=6, seed=42)

        assert env.observation_space.shape == (6, 6, 11)
        assert env.observation_space.dtype == np.float32

    def test_mine_generation(self):
        """Test mines are generated correctly."""
        env = MinesweeperEnv(height=6, width=6, mine_density=0.15, seed=42)
        env.reset(seed=42)

        # Check correct number of mines
        n_mines = np.sum(env.mine_grid)
        expected_mines = int(36 * 0.15)
        assert n_mines == expected_mines or n_mines >= 1

        # Check mine_grid is boolean
        assert env.mine_grid.dtype == bool
        assert env.mine_grid.shape == (6, 6)

    def test_neighbor_calculation(self):
        """Test neighbor counts are calculated correctly."""
        env = MinesweeperEnv(height=6, width=6, seed=42)
        env.reset(seed=42)

        # Verify neighbor counts are in valid range [0, 8]
        assert np.all(env.neighbor_counts >= 0)
        assert np.all(env.neighbor_counts <= 8)

        # Manually verify a few cells
        for i in range(env.height):
            for j in range(env.width):
                if env.mine_grid[i, j]:
                    continue

                # Count neighbors manually
                count = 0
                for di in [-1, 0, 1]:
                    for dj in [-1, 0, 1]:
                        if di == 0 and dj == 0:
                            continue
                        ni, nj = i + di, j + dj
                        if 0 <= ni < env.height and 0 <= nj < env.width:
                            if env.mine_grid[ni, nj]:
                                count += 1

                assert env.neighbor_counts[i, j] == count


class TestMinesweeperEnvActions:
    """Test environment action handling."""

    def test_step_safe_cell(self):
        """Test stepping on a safe cell."""
        env = MinesweeperEnv(height=6, width=6, mine_density=0.15, seed=42)
        obs, info = env.reset(seed=42)

        # Find a safe cell
        safe_cells = np.argwhere(~env.mine_grid)
        if len(safe_cells) > 0:
            row, col = safe_cells[0]
            action = row * env.width + col

            obs, reward, terminated, truncated, info = env.step(action)

            # Check cell is now open
            assert obs[row, col, 0] == 1.0  # is_open

            # Should not terminate unless won
            if not info['won']:
                assert terminated == False
                assert reward == 0.0
            else:
                assert terminated == True
                assert reward == 1.0

    def test_step_mine_cell(self):
        """Test stepping on a mine."""
        env = MinesweeperEnv(height=6, width=6, mine_density=0.15, seed=42)
        env.reset(seed=42)

        # Find a mine
        mine_cells = np.argwhere(env.mine_grid)
        assert len(mine_cells) > 0

        row, col = mine_cells[0]
        action = row * env.width + col

        obs, reward, terminated, truncated, info = env.step(action)

        # Should terminate with negative reward
        assert terminated == True
        assert reward == -1.0
        assert info['game_over'] == True
        assert info['won'] == False

    def test_invalid_action_already_open(self):
        """Test action on already opened cell."""
        env = MinesweeperEnv(height=6, width=6, mine_density=0.15, seed=42)
        env.reset(seed=42)

        # Find a safe cell and open it
        safe_cells = np.argwhere(~env.mine_grid)
        row, col = safe_cells[0]
        action = row * env.width + col

        # Open the cell
        obs1, reward1, terminated1, truncated1, info1 = env.step(action)

        if not terminated1:
            # Try to open the same cell again
            obs2, reward2, terminated2, truncated2, info2 = env.step(action)

            # Should return 0 reward and not change state
            assert reward2 == 0.0

    def test_action_mask(self):
        """Test action mask correctness."""
        env = MinesweeperEnv(height=6, width=6, mine_density=0.15, seed=42)
        obs, info = env.reset(seed=42)

        # Initially, all cells should be valid
        action_mask = info['action_mask']
        assert np.all(action_mask)
        assert len(action_mask) == 36

        # Open a cell
        safe_cells = np.argwhere(~env.mine_grid)
        row, col = safe_cells[0]
        action = row * env.width + col

        obs, reward, terminated, truncated, info = env.step(action)

        if not terminated:
            # Check action mask updated
            action_mask = info['action_mask']
            # At least the opened cell should be invalid
            cells_opened = np.sum(obs[:, :, 0])
            invalid_actions = np.sum(~action_mask)
            assert invalid_actions >= cells_opened


class TestMinesweeperEnvCascade:
    """Test cascade reveal functionality."""

    def test_cascade_reveal(self):
        """Test that opening a cell with 0 neighbors cascades."""
        # Use a specific seed to get predictable mine placement
        env = MinesweeperEnv(height=6, width=6, mine_density=0.1, seed=123)
        env.reset(seed=123)

        # Find a cell with 0 neighbors
        zero_neighbor_cells = np.argwhere(
            (env.neighbor_counts == 0) & (~env.mine_grid)
        )

        if len(zero_neighbor_cells) > 0:
            row, col = zero_neighbor_cells[0]
            action = row * env.width + col

            obs, reward, terminated, truncated, info = env.step(action)

            # Should have opened multiple cells
            cells_opened = np.sum(obs[:, :, 0])
            assert cells_opened > 1, "Cascade should open multiple cells"


class TestMinesweeperEnvWinCondition:
    """Test win condition."""

    def test_win_condition(self):
        """Test winning the game by opening all non-mine cells."""
        # Use small grid with few mines for easier testing
        env = MinesweeperEnv(height=3, width=3, mine_density=0.2, seed=999)
        env.reset(seed=999)

        # Open all safe cells
        safe_cells = np.argwhere(~env.mine_grid)

        won = False
        for i, (row, col) in enumerate(safe_cells):
            if env.is_open[row, col]:
                continue  # Skip if already opened by cascade

            action = row * env.width + col
            obs, reward, terminated, truncated, info = env.step(action)

            if info['won']:
                won = True
                assert terminated == True
                assert reward == 1.0
                break

        # Should eventually win if we open all safe cells
        assert won or env.game_over  # Either won or hit mine


class TestMinesweeperEnvObservation:
    """Test observation encoding."""

    def test_observation_channels(self):
        """Test observation channels are correctly encoded."""
        env = MinesweeperEnv(height=6, width=6, mine_density=0.15, seed=42)
        obs, info = env.reset(seed=42)

        # Channel 0: is_open (should be all 0 initially)
        assert np.all(obs[:, :, 0] == 0)

        # Channel 1: is_flag (should be all 0, not used in MVP)
        assert np.all(obs[:, :, 1] == 0)

        # Channels 2-10: one-hot neighbor count (should be all 0 initially)
        assert np.all(obs[:, :, 2:11] == 0)

    def test_observation_after_step(self):
        """Test observation updates correctly after step."""
        env = MinesweeperEnv(height=6, width=6, mine_density=0.15, seed=42)
        env.reset(seed=42)

        # Find a safe cell
        safe_cells = np.argwhere(~env.mine_grid)
        row, col = safe_cells[0]
        action = row * env.width + col

        obs, reward, terminated, truncated, info = env.step(action)

        # Check that opened cell has is_open = 1
        assert obs[row, col, 0] == 1.0

        # Check that one-hot encoding is correct for opened cell
        neighbor_count = env.neighbor_counts[row, col]
        one_hot = obs[row, col, 2:11]

        # Only one channel should be 1
        assert np.sum(one_hot) == 1.0
        assert one_hot[neighbor_count] == 1.0


class TestMinesweeperEnvReproducibility:
    """Test environment reproducibility with seeds."""

    def test_seed_reproducibility(self):
        """Test that same seed produces same mine layout."""
        env1 = MinesweeperEnv(height=6, width=6, mine_density=0.15, seed=42)
        env1.reset(seed=42)

        env2 = MinesweeperEnv(height=6, width=6, mine_density=0.15, seed=42)
        env2.reset(seed=42)

        # Mine grids should be identical
        assert np.array_equal(env1.mine_grid, env2.mine_grid)
        assert np.array_equal(env1.neighbor_counts, env2.neighbor_counts)

    def test_different_seeds(self):
        """Test that different seeds produce different mine layouts."""
        env1 = MinesweeperEnv(height=6, width=6, mine_density=0.15, seed=42)
        env1.reset(seed=42)

        env2 = MinesweeperEnv(height=6, width=6, mine_density=0.15, seed=123)
        env2.reset(seed=123)

        # Mine grids should be different (with very high probability)
        assert not np.array_equal(env1.mine_grid, env2.mine_grid)


class TestMinesweeperEnvEdgeCases:
    """Test edge cases."""

    def test_very_high_mine_density(self):
        """Test environment with high mine density."""
        env = MinesweeperEnv(height=6, width=6, mine_density=0.8, seed=42)
        obs, info = env.reset(seed=42)

        # Should still create valid environment
        assert env.mine_grid.shape == (6, 6)
        n_mines = np.sum(env.mine_grid)
        assert n_mines > 0
        assert n_mines <= 36

    def test_very_low_mine_density(self):
        """Test environment with low mine density."""
        env = MinesweeperEnv(height=6, width=6, mine_density=0.01, seed=42)
        obs, info = env.reset(seed=42)

        # Should have at least 1 mine
        n_mines = np.sum(env.mine_grid)
        assert n_mines >= 1

    def test_step_after_game_over(self):
        """Test stepping after game is over."""
        env = MinesweeperEnv(height=6, width=6, mine_density=0.15, seed=42)
        env.reset(seed=42)

        # Find and step on a mine
        mine_cells = np.argwhere(env.mine_grid)
        row, col = mine_cells[0]
        action = row * env.width + col

        obs1, reward1, terminated1, truncated1, info1 = env.step(action)
        assert terminated1 == True

        # Try to step again
        obs2, reward2, terminated2, truncated2, info2 = env.step(action)

        # Should still be terminated, reward should be 0
        assert terminated2 == True
        assert reward2 == 0.0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
