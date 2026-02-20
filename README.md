# Reinforcement Learning Agent for Minesweeper

This project explores the use of **value-based reinforcement learning** to train an agent that plays the classic game **Minesweeper**.

The goal is not to perfectly solve Minesweeper, but to understand how different Deep Q-Learning variants behave in environments with:

- Incomplete information  
- Sparse rewards  
- High penalty for mistakes  

The project was implemented end-to-end, including the environment, agent architectures, training pipeline, and evaluation logic.

---

## Problem Overview

Minesweeper presents several challenges for reinforcement learning agents:

- The agent does not have access to the full game state and must act based only on revealed clues.
- Rewards are sparse and often delayed.
- A single incorrect action usually terminates the episode.
- Small changes in difficulty (e.g., mine density) drastically affect learnability.

Because of these properties, Minesweeper serves as a strong testbed for studying:

- Training stability  
- Value estimation behavior  
- Algorithmic limits of value-based RL methods  

---

## Implemented Approaches

The following Deep Q-Learning variants are implemented and compared:

- **DQN (Deep Q-Network)**
- **Double DQN (DDQN)** – reduces overestimation bias

Both agents optionally support a **Dueling Network Architecture**, which separates:

- State-value estimation  
- Action-advantage estimation  

All agents:

- Share a common convolutional backbone  
- Use experience replay  
- Use target networks for stability  

---

## Environment Design

- Custom Minesweeper environment with configurable board size and mine density  
- Board represented as a multi-channel tensor encoding revealed cells and numeric clues  
- Discrete action space corresponding to cell selection  
- Reward shaping to provide intermediate learning signals while preserving terminal outcomes  

### Supported Configurations

- 5×5 boards with varying mine densities  
- 6×6 boards with reduced mine density for scalability experiments  

---

## Key Observations

- Agents learn stable strategies on smaller boards and easier configurations.
- Training becomes unstable as mine density increases.
- Performance drops sharply beyond a difficulty threshold.
- Double and Dueling variants improve value estimation stability.
- Architectural improvements help but do not eliminate fundamental difficulty limits.
- Learned policies converge to different but strategically equivalent opening moves, reflecting multiple local optima.

The project emphasizes **understanding why learning works or fails**, rather than maximizing raw performance.

---

## Repository Structure

```
.
├── agents/                 # DQN, DDQN, Dueling implementations
├── minesweeper_env/        # Custom Minesweeper environment
├── configs/                # Training and environment configurations
├── train_all.py            # Training entry point
├── evaluate_all.py         # Evaluation scripts
├── quick_train_test.py     # Lightweight test runs
├── RESULTS_ANALYSIS.md     # Summary of experimental observations
├── requirements.txt
└── README.md
```

---

## Running the Project

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train Agents

```bash
python train_all.py
```

### 3. Evaluate Trained Models

```bash
python evaluate_all.py
```

Configuration files inside `configs/` can be modified to experiment with different board sizes and difficulty levels.

---

## Notes

- This project is intended as a **learning and experimentation exercise** in reinforcement learning.
- It does not aim to outperform specialized logical or probabilistic Minesweeper solvers.
- Results highlight practical limits of value-based RL in highly uncertain, sparse-reward environments.