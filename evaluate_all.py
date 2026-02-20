"""Comprehensive evaluation script for all trained models.

Evaluation Protocol (Option A - Thorough):
- For each algorithm (4 total)
- For each training seed (3: seeds 0, 1, 2)
- For each evaluation environment seed (10: seeds 0-9)
- Run 100 episodes per evaluation seed
- Total: 4 algos × 3 train seeds × 10 eval seeds × 100 eps = 12,000 episodes

This provides robust statistical comparison across algorithms.

Usage:
    # Evaluate all models
    python evaluate_all.py --run-dir runs/

    # Evaluate specific algorithm
    python evaluate_all.py --run-dir runs/ --algo dqn

    # Quick evaluation (fewer seeds/episodes for testing)
    python evaluate_all.py --run-dir runs/ --eval-seeds 3 --episodes 50

Output:
    results/evaluation_results.csv - Complete results for all evaluations
    results/summary_statistics.json - Aggregated statistics per algorithm
"""

import argparse
import pandas as pd
import numpy as np
import torch
from pathlib import Path
from typing import Dict, List
import json
from tqdm import tqdm
from datetime import datetime

from minesweeper_env import MinesweeperEnv
from agents import DQNAgent, DDQNAgent, MinesweeperCNN, DuelingDQNNetwork
from training.evaluate import evaluate_agent


def find_trained_models(run_dir: Path, algo_filter: str = None) -> List[Dict]:
    """Find all trained model checkpoints.

    Args:
        run_dir: Directory containing training runs
        algo_filter: Filter for specific algorithm (e.g., 'dqn', 'ddqn')

    Returns:
        List of dictionaries with model information
    """
    models = []

    # Find all final checkpoints
    checkpoint_files = list(run_dir.glob('*/final.pt'))

    for checkpoint_path in checkpoint_files:
        # Extract information from path
        # Expected format: runs/dqn_seed0_20251110_123456/final.pt
        run_name = checkpoint_path.parent.name

        # Parse algorithm name and seed
        parts = run_name.split('_')
        if 'dueling' in run_name:
            if 'ddqn' in run_name:
                algo = 'dueling_ddqn'
            else:
                algo = 'dueling_dqn'
        elif 'ddqn' in run_name:
            algo = 'ddqn'
        else:
            algo = 'dqn'

        # Extract seed (look for 'seedN' pattern)
        seed = None
        for part in parts:
            if part.startswith('seed'):
                try:
                    seed = int(part.replace('seed', ''))
                    break
                except ValueError:
                    continue

        if seed is None:
            print(f"Warning: Could not extract seed from {run_name}, skipping...")
            continue

        # Filter by algorithm if specified
        if algo_filter and algo != algo_filter:
            continue

        models.append({
            'algorithm': algo,
            'train_seed': seed,
            'checkpoint_path': str(checkpoint_path),
            'run_dir': str(checkpoint_path.parent)
        })

    return sorted(models, key=lambda x: (x['algorithm'], x['train_seed']))


def load_agent_from_checkpoint(checkpoint_path: str, device: str = 'cpu'):
    """Load trained agent from checkpoint.

    Args:
        checkpoint_path: Path to checkpoint file
        device: Device for computation

    Returns:
        Loaded agent instance
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Determine algorithm and network type from checkpoint
    checkpoint_name = Path(checkpoint_path).parent.name.lower()

    # Determine agent class
    if 'ddqn' in checkpoint_name:
        agent_class = DDQNAgent
    else:
        agent_class = DQNAgent

    # Determine network class
    if 'dueling' in checkpoint_name:
        network_class = DuelingDQNNetwork
    else:
        network_class = MinesweeperCNN

    # Create agent
    # Try to get config from checkpoint, otherwise use defaults
    try:
        config = checkpoint['config']
        obs_shape = config['obs_shape']
        n_actions = config['n_actions']
        gamma = config['gamma']
    except KeyError:
        # Fallback to default 6x6 board
        obs_shape = (6, 6, 11)
        n_actions = 36
        gamma = 0.99

    agent = agent_class(
        obs_shape=obs_shape,
        n_actions=n_actions,
        network_class=network_class,
        gamma=gamma,
        device=device
    )

    # Load weights
    agent.online_net.load_state_dict(checkpoint['online_net'])
    agent.target_net.load_state_dict(checkpoint['target_net'])

    return agent


def evaluate_model_on_seeds(agent, env_config: Dict, eval_seeds: List[int],
                            episodes_per_seed: int, epsilon: float = 0.05) -> List[Dict]:
    """Evaluate model on multiple environment seeds.

    Args:
        agent: Trained agent
        env_config: Environment configuration
        eval_seeds: List of environment seeds to evaluate on
        episodes_per_seed: Number of episodes per seed
        epsilon: Epsilon for evaluation (default: 0.05)

    Returns:
        List of evaluation results, one per seed
    """
    results = []

    for eval_seed in tqdm(eval_seeds, desc="Evaluation seeds", leave=False):
        # Create environment with specific seed
        env = MinesweeperEnv(
            height=env_config['rows'],
            width=env_config['cols'],
            mine_density=env_config['mine_density'],
            max_steps=env_config.get('max_steps', 180),
            seed=eval_seed
        )

        # Evaluate
        metrics = evaluate_agent(
            agent=agent,
            env=env,
            n_episodes=episodes_per_seed,
            epsilon=epsilon,
            seed=eval_seed
        )

        metrics['eval_seed'] = eval_seed
        results.append(metrics)

    return results


def main():
    parser = argparse.ArgumentParser(
        description='Comprehensive evaluation of all trained models',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--run-dir', type=str, default='runs',
                        help='Directory containing training runs')
    parser.add_argument('--algo', type=str, choices=['dqn', 'ddqn', 'dueling_dqn', 'dueling_ddqn'],
                        help='Evaluate only specific algorithm')
    parser.add_argument('--eval-seeds', type=int, default=10,
                        help='Number of evaluation seeds (default: 10)')
    parser.add_argument('--episodes', type=int, default=100,
                        help='Episodes per evaluation seed (default: 100)')
    parser.add_argument('--epsilon', type=float, default=0.05,
                        help='Epsilon for evaluation (default: 0.05)')
    parser.add_argument('--device', type=str, default='cpu',
                        choices=['cpu', 'cuda'],
                        help='Device for evaluation')
    parser.add_argument('--output-dir', type=str, default='results',
                        help='Output directory for results')

    args = parser.parse_args()

    # Setup
    run_dir = Path(args.run_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find all trained models
    models = find_trained_models(run_dir, algo_filter=args.algo)

    if not models:
        print(f"No trained models found in {run_dir}")
        print("Expected directory structure: runs/dqn_seed0_*/final.pt")
        return

    print("\n" + "="*80)
    print("COMPREHENSIVE EVALUATION")
    print("="*80)
    print(f"Found {len(models)} trained models")
    print(f"Evaluation seeds: {args.eval_seeds} (seeds 0-{args.eval_seeds-1})")
    print(f"Episodes per seed: {args.episodes}")
    print(f"Total episodes: {len(models)} models × {args.eval_seeds} seeds × {args.episodes} eps = {len(models) * args.eval_seeds * args.episodes:,}")
    print(f"Device: {args.device}")
    print("="*80 + "\n")

    # Environment configuration (assume 6x6 board)
    env_config = {
        'rows': 6,
        'cols': 6,
        'mine_density': 0.15,
        'max_steps': 180
    }

    eval_seeds = list(range(args.eval_seeds))

    # Evaluate all models
    all_results = []

    for i, model_info in enumerate(models, 1):
        print(f"\n[{i}/{len(models)}] Evaluating {model_info['algorithm'].upper()} "
              f"(train_seed={model_info['train_seed']})")
        print(f"Checkpoint: {model_info['checkpoint_path']}")

        try:
            # Load agent
            agent = load_agent_from_checkpoint(
                model_info['checkpoint_path'],
                device=args.device
            )

            # Evaluate on all seeds
            seed_results = evaluate_model_on_seeds(
                agent=agent,
                env_config=env_config,
                eval_seeds=eval_seeds,
                episodes_per_seed=args.episodes,
                epsilon=args.epsilon
            )

            # Add model info to each result
            for result in seed_results:
                result.update({
                    'algorithm': model_info['algorithm'],
                    'train_seed': model_info['train_seed'],
                    'checkpoint_path': model_info['checkpoint_path']
                })
                all_results.append(result)

            # Print summary for this model
            win_rates = [r['win_rate'] for r in seed_results]
            biases = [r['overestimation_bias'] for r in seed_results]
            print(f"  Win rate: {np.mean(win_rates):.1%} ± {np.std(win_rates):.1%}")
            print(f"  Bias: {np.mean(biases):+.4f} ± {np.std(biases):.4f}")

        except Exception as e:
            print(f"  ERROR: {e}")
            continue

    # Save detailed results
    if all_results:
        df = pd.DataFrame(all_results)
        csv_path = output_dir / 'evaluation_results.csv'
        df.to_csv(csv_path, index=False)
        print(f"\n✓ Detailed results saved to: {csv_path}")

        # Compute summary statistics
        summary = {}
        for algo in df['algorithm'].unique():
            algo_data = df[df['algorithm'] == algo]
            summary[algo] = {
                'win_rate_mean': float(algo_data['win_rate'].mean()),
                'win_rate_std': float(algo_data['win_rate'].std()),
                'bias_mean': float(algo_data['overestimation_bias'].mean()),
                'bias_std': float(algo_data['overestimation_bias'].std()),
                'mean_reward': float(algo_data['mean_reward'].mean()),
                'n_evaluations': len(algo_data)
            }

        # Save summary
        summary_path = output_dir / 'summary_statistics.json'
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        print(f"✓ Summary statistics saved to: {summary_path}")

        # Print final comparison
        print("\n" + "="*80)
        print("FINAL RESULTS")
        print("="*80)
        for algo, stats in summary.items():
            print(f"\n{algo.upper().replace('_', ' ')}:")
            print(f"  Win Rate: {stats['win_rate_mean']:.1%} ± {stats['win_rate_std']:.1%}")
            print(f"  Overestimation Bias: {stats['bias_mean']:+.4f} ± {stats['bias_std']:.4f}")
            print(f"  Mean Reward: {stats['mean_reward']:.3f}")
        print("="*80 + "\n")

        print("Next steps:")
        print("1. Generate plots:")
        print(f"   python -m utils.plotting --results {csv_path}")
        print("2. Run statistical tests:")
        print(f"   python stats.py --results {csv_path}")

    else:
        print("\nNo results generated. Check for errors above.")


if __name__ == '__main__':
    main()
