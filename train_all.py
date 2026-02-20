"""Master training script for all 4 DQN algorithm variants.

Trains all combinations of:
- Network: Standard CNN vs Dueling CNN
- Target: Standard DQN vs Double DQN (DDQN)

Algorithms:
1. DQN - Standard network + standard targets
2. DDQN - Standard network + double targets
3. Dueling DQN - Dueling network + standard targets
4. Dueling DDQN - Dueling network + double targets

Training seeds: 0, 1, 2 (3 per algorithm)
Total: 4 algorithms × 3 seeds = 12 training runs

Usage:
    python train_all.py --config configs/mines_6x6.yaml
    python train_all.py --algo dqn --seeds 0 1 2  # Train only DQN
    python train_all.py --resume  # Resume from last checkpoint
"""

import argparse
import yaml
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List

from minesweeper_env import MinesweeperEnv
from agents import DQNAgent, DDQNAgent, MinesweeperCNN, DuelingDQNNetwork
from training.train import train


# Algorithm configurations
ALGORITHMS = {
    'dqn': {
        'agent_class': DQNAgent,
        'network_class': MinesweeperCNN,
        'description': 'Standard DQN (baseline)'
    },
    'ddqn': {
        'agent_class': DDQNAgent,
        'network_class': MinesweeperCNN,
        'description': 'Double DQN (reduces overestimation)'
    },
    'dueling_dqn': {
        'agent_class': DQNAgent,
        'network_class': DuelingDQNNetwork,
        'description': 'Dueling DQN (better value learning)'
    },
    'dueling_ddqn': {
        'agent_class': DDQNAgent,
        'network_class': DuelingDQNNetwork,
        'description': 'Dueling Double DQN (best: both improvements)'
    }
}

DEFAULT_SEEDS = [0, 1, 2]


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file.

    Args:
        config_path: Path to config YAML file

    Returns:
        Configuration dictionary
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def train_single_run(algo_name: str, seed: int, config_path: str,
                     output_dir: Path, resume: bool = False) -> Dict[str, Any]:
    """Train a single algorithm with a specific seed.

    Args:
        algo_name: Algorithm name ('dqn', 'ddqn', 'dueling_dqn', 'dueling_ddqn')
        seed: Random seed for training
        config_path: Path to configuration file
        output_dir: Directory to save results
        resume: Whether to resume from checkpoint

    Returns:
        Dictionary with training results
    """
    algo_config = ALGORITHMS[algo_name]

    print("\n" + "="*80)
    print(f"Training: {algo_name.upper()} with seed {seed}")
    print(f"Description: {algo_config['description']}")
    print("="*80)

    # Determine checkpoint path for resume
    checkpoint_path = None
    if resume:
        # Look for existing run directories
        existing_runs = list(output_dir.glob(f"{algo_name}_seed{seed}_*"))
        if existing_runs:
            latest_run = max(existing_runs, key=lambda p: p.name)
            checkpoints = list(latest_run.glob('checkpoint_*.pt'))
            if checkpoints:
                checkpoint_path = str(max(checkpoints, key=lambda p: int(p.stem.split('_')[1])))
                print(f"Resuming from: {checkpoint_path}")

    # Train using the training module's train function
    start_time = time.time()
    train(config_path, algo_name, seed, checkpoint_path)
    training_time = time.time() - start_time

    # Find the generated run directory
    run_dirs = list(output_dir.glob(f"{algo_name}_seed{seed}_*"))
    if run_dirs:
        run_dir = max(run_dirs, key=lambda p: p.stat().st_mtime)
    else:
        run_dir = output_dir / f"{algo_name}_seed{seed}"

    print(f"\n{'='*80}")
    print(f"Training completed for {algo_name.upper()} seed {seed}")
    print(f"Time elapsed: {training_time/3600:.2f} hours")
    print(f"Results saved to: {run_dir}")
    print(f"{'='*80}\n")

    return {
        'algorithm': algo_name,
        'seed': seed,
        'training_time': training_time,
        'run_dir': str(run_dir),
        'final_checkpoint': str(run_dir / 'final.pt')
    }


def main():
    parser = argparse.ArgumentParser(
        description='Train all DQN algorithm variants on Minesweeper',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--config', type=str, default='configs/mines_6x6.yaml',
                        help='Path to config file')
    parser.add_argument('--algo', type=str, nargs='+',
                        choices=list(ALGORITHMS.keys()) + ['all'],
                        default=['all'],
                        help='Algorithms to train (default: all)')
    parser.add_argument('--seeds', type=int, nargs='+', default=DEFAULT_SEEDS,
                        help='Training seeds (default: 0 1 2)')
    parser.add_argument('--output-dir', type=str, default='runs',
                        help='Output directory for results')
    parser.add_argument('--resume', action='store_true',
                        help='Resume from last checkpoint if available')
    parser.add_argument('--sequential', action='store_true', default=True,
                        help='Train algorithms sequentially (default: True)')
    parser.add_argument('--yes', '-y', action='store_true',
                        help='Skip confirmation prompt (for automated/background runs)')

    args = parser.parse_args()

    # Load config
    config = load_config(args.config)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Determine which algorithms to train
    if 'all' in args.algo:
        algorithms_to_train = list(ALGORITHMS.keys())
    else:
        algorithms_to_train = args.algo

    print("\n" + "="*80)
    print("MINESWEEPER DQN COMPARISON - TRAINING ALL ALGORITHMS")
    print("="*80)
    print(f"Algorithms: {', '.join([a.upper() for a in algorithms_to_train])}")
    print(f"Seeds: {args.seeds}")
    print(f"Total runs: {len(algorithms_to_train)} algorithms × {len(args.seeds)} seeds = {len(algorithms_to_train) * len(args.seeds)}")
    print(f"Config: {args.config}")
    print(f"Output directory: {output_dir}")
    print(f"Device: {config.get('device', 'cpu')}")
    print("="*80 + "\n")

    # Confirm before starting
    total_steps = config['train']['total_steps']
    estimated_time = (total_steps / 13000) * len(algorithms_to_train) * len(args.seeds) / 3600  # ~13k steps/sec
    print(f"Estimated total time: ~{estimated_time:.1f} hours")

    if not args.resume and not args.yes:
        import sys
        if sys.stdin.isatty():
            response = input("\nProceed with training? (yes/no): ")
            if response.lower() not in ['yes', 'y']:
                print("Training cancelled.")
                return
        else:
            print("\nRunning in non-interactive mode. Use --yes flag to confirm.")
            print("Training cancelled. Rerun with --yes flag to proceed.")
            return

    # Train all combinations
    results = []
    start_time = time.time()

    for algo_name in algorithms_to_train:
        for seed in args.seeds:
            try:
                result = train_single_run(
                    algo_name=algo_name,
                    seed=seed,
                    config_path=args.config,
                    output_dir=output_dir,
                    resume=args.resume
                )
                results.append(result)
            except Exception as e:
                print(f"\n{'!'*80}")
                print(f"ERROR: Training failed for {algo_name} seed {seed}")
                print(f"Error: {e}")
                print(f"{'!'*80}\n")
                continue

    total_time = time.time() - start_time

    # Print summary
    print("\n" + "="*80)
    print("TRAINING COMPLETE")
    print("="*80)
    print(f"Total time: {total_time/3600:.2f} hours")
    print(f"Successful runs: {len(results)}/{len(algorithms_to_train) * len(args.seeds)}")
    print("\nResults:")
    for result in results:
        print(f"  {result['algorithm'].upper()} seed{result['seed']}: "
              f"{result['training_time']/3600:.2f}h → {result['final_checkpoint']}")
    print("="*80 + "\n")

    print("Next steps:")
    print("1. Evaluate all trained models:")
    print(f"   python -m training.evaluate --run-dir {output_dir} --eval-seeds 10")
    print("2. Generate plots and analysis:")
    print(f"   python -m utils.plotting --run-dirs {output_dir}/*/")
    print("3. Run statistical tests:")
    print(f"   python stats.py --results-csv results/evaluation_results.csv")


if __name__ == '__main__':
    main()
