# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/),
and this project adheres to [Semantic Versioning](https://semver.org/).

---

## [1.0.0] - 2026-08-26

First stable release.

### Added

- Classic Snake game rendered with Pygame on a 30x20 grid
- Deep Q-Network (DQN) agent that learns to play autonomously
- Double DQN with separate active and target networks for stable training
- Experience replay buffer holding 100,000 transitions with batch size 128
- Epsilon-greedy exploration with decay (starts at 1.0, decays by 0.95 per step)
- Reward shaping system (+10 food, -10 death, -0.05 per step)
- 16-dimensional state encoding (direction, food position, wall proximity, body danger)
- Feedforward neural network with LayerNorm, ReLU, and Dropout (16 -> 128 -> 128 -> 64 -> 4)
- Live Matplotlib training plots showing loss, scores, and rewards per episode
- Automatic model saving when a new high score is achieved
- Persistent high score tracking across sessions via `best_score.txt`
- Hardware acceleration with auto-detection for CUDA, MPS, and CPU
- In-game controls for restart (R) and quit (Q)
- Game speed scaling that increases as the snake eats more food
- Gradient clipping (max norm 1.0) and learning rate scheduling (StepLR)
- Project configuration via `pyproject.toml` with `uv` as the package manager
- MIT License

### Technical Details

- Python 3.12 required
- Dependencies: Pygame 2.6+, PyTorch 2.13+, Matplotlib 3.11+
- Target network syncs every 1,000 training steps
- Training uses Huber (Smooth L1) loss with the Adam optimizer
- Model weights saved to `agent/model/snake_model_v1.pt`
