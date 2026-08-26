# Snake DQN Agent

A Snake game powered by a Deep Q-Network (DQN) reinforcement learning agent.
The AI learns to play Snake from scratch using experience replay, Double DQN,
and a PyTorch neural network, with live training visualisation alongside the
game window.

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Status: v1.0.0](https://img.shields.io/badge/status-v1.0.0-orange.svg)](#changelog)

---

## Table of Contents

- [About](#about)
- [Features](#features)
- [How the AI Works](#how-the-ai-works)
- [Architecture](#architecture)
- [Prerequisites](#prerequisites)
- [Setup and Run](#setup-and-run)
- [Controls](#controls)
- [Project Structure](#project-structure)
- [Contributing](#contributing)
- [Changelog](#changelog)
- [License](#license)

---

## About

This project implements a classic Snake game where an autonomous agent learns
optimal play through reinforcement learning. Instead of hand-coded rules, the
agent discovers strategies by interacting with the game environment, receiving
rewards for eating food and penalties for dying, and refining its policy over
thousands of episodes.

Live Matplotlib charts display loss, score, and reward curves in real time,
giving direct insight into the training process as the agent improves.

---

## Features

- **Deep Q-Network agent** - learns to play Snake from scratch with no hardcoded rules
- **Live training plots** - Matplotlib graphs update each episode showing loss, scores, and rewards
- **Double DQN** - separate active and target networks for more stable training
- **Experience replay** - 100,000-transition buffer with batch sampling for decorrelated updates
- **Model persistence** - best-performing weights auto-saved to `agent/model/`
- **High score tracking** - persistent across sessions via `best_score.txt`
- **Hardware acceleration** - auto-detects CUDA (NVIDIA), MPS (Apple Silicon), or falls back to CPU
- **Configurable** - grid size, speed scaling, and training hyperparameters are easily adjustable

---

## How the AI Works

### State Representation

The agent observes a **16-dimensional binary vector** encoding:

| Category             | Flags | Description                                    |
|----------------------|-------|------------------------------------------------|
| Current direction    | 4     | Which way the snake is currently moving         |
| Food relative to head| 4     | Whether food is up, down, left, or right        |
| Wall proximity       | 4     | Whether a wall is adjacent in each direction    |
| Body collision danger| 4     | Whether moving in each direction would hit self |

### Decision Process

A feedforward neural network maps each state vector to **Q-values** for four
possible actions: UP, DOWN, LEFT, RIGHT. The agent selects the action with the
highest Q-value (exploitation) or a random action (exploration) based on a
decaying epsilon schedule.

### Training Algorithm

- **Double DQN** - the active network selects actions while the target network
  evaluates them, reducing overestimation bias
- **Experience replay** - transitions are stored in a 100,000-sample buffer and
  sampled in mini-batches of 128 for training
- **Epsilon-greedy exploration** - epsilon starts at 1.0 (fully random) and
  decays by a factor of 0.95 each training step, with a minimum of 0.01
- **Reward shaping** - +10 for eating food, -10 for death, -0.05 per step to
  encourage efficient paths
- **Target network sync** - the target network is updated from the active network
  every 1,000 training steps

### Neural Network Architecture

```
Input (16)
  -> Linear(16, 128) -> LayerNorm -> ReLU
  -> Linear(128, 128) -> LayerNorm -> ReLU -> Dropout(0.1)
  -> Linear(128, 64)  -> LayerNorm -> ReLU -> Dropout(0.1)
  -> Linear(64, 4)
Output: Q-values for [UP, DOWN, LEFT, RIGHT]
```

---

## Architecture

The project is organised into three core modules:

| File                  | Purpose                                        |
|-----------------------|------------------------------------------------|
| `main.py`             | Game loop, Pygame rendering, score tracking    |
| `agent/agent.py`      | DQN agent, training logic, replay memory       |
| `agent/neural_net.py` | PyTorch neural network definition              |
| `agent/model/`        | Directory for saved model weights              |

---

## Prerequisites

- **Python 3.12** or higher
- **uv** (recommended) - [install from astral.sh](https://docs.astral.sh/uv/)

---

## Setup and Run

### Option 1: Using uv (recommended)

```bash
uv sync
uv run python main.py
```

### Option 2: Using pip and venv

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e .
python main.py
```

> On macOS or Linux, activate the virtual environment with
> `source .venv/bin/activate` instead.

---

## Controls

| Key | Action  |
|-----|---------|
| R   | Restart |
| Q   | Quit    |

Close the game window or press **Ctrl+C** in the terminal to exit.

---

## Project Structure

```
snake-dqn-agent/
├── main.py                     # Game loop, rendering, scoring
├── agent/
│   ├── agent.py                # DQN agent and replay memory
│   ├── neural_net.py           # PyTorch neural network
│   └── model/
│       └── snake_model_v1.pt   # Pre-trained or auto-saved weights
├── pyproject.toml              # Project metadata and dependencies
├── uv.lock                     # Lockfile (uv)
├── .python-version             # Python version pin
├── best_score.txt              # Persistent high score
├── CONTRIBUTORS.md             # Project contributors
├── CHANGELOG.md                # Release history
├── LICENSE                     # MIT License
└── README.md                   # This file
```

---

## Contributing

Contributions are welcome. Please see [CONTRIBUTORS.md](CONTRIBUTORS.md) for
the contributor list and guidelines on how to add yourself.

---

## Changelog

See [CHANGELOG.md](CHANGELOG.md) for the full release history.

---

## License

This project is licensed under the **MIT License**. See [LICENSE](LICENSE) for
details.

---

## Acknowledgements

Built with [PyTorch](https://pytorch.org/),
[Pygame](https://www.pygame.org/), and
[Matplotlib](https://matplotlib.org/).
