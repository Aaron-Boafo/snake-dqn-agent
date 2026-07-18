# Snake AI

A Snake game played by a Deep Q-Network (DQN) reinforcement learning agent. The AI learns to play Snake from scratch using experience replay, double DQN, and a PyTorch neural network. Live training graphs are shown alongside the game window.

## Features

- AI agent trained with **Deep Q-Networks (DQN)**
- **Live Matplotlib plots** — loss, scores, and reward per episode updated in real time
- **Model persistence** — best-performing weights auto-saved to `agent/model/`
- **High score tracking** — persistent across sessions via `best_score.txt`
- **Hardware acceleration** — auto-detects CUDA (NVIDIA), MPS (Apple Silicon), or CPU
- **Configurable** — grid size, speed scaling, and training parameters easily adjustable in code

## How the AI Works

The agent's state is a **16-dimensional vector** encoding:
- Current direction (4 flags)
- Food position relative to head (4 flags)
- Wall proximity in each direction (4 flags)
- Danger of body collision in each direction (4 flags)

A feedforward neural network (with LayerNorm, Dropout, and residual-style layers) maps states to **Q-values** for 4 actions (UP, DOWN, LEFT, RIGHT). The agent uses:

- **Double DQN** — separate active and target networks for stable training
- **Experience replay** — buffer of 100,000 past transitions, sampled in batches of 128
- **Epsilon-greedy exploration** — starts fully random, decays by 0.95 per training step
- **Reward shaping** — +10 for food, −10 for death, −0.05 per step (encourages efficiency)

## Prerequisites

- **Python 3.12+**
- **uv** (recommended) — [install from astral.sh](https://docs.astral.sh/uv/)

## Setup & Run

### Using uv (recommended)

```powershell
uv sync
uv run python main.py
```

### Using pip

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -e .
python main.py
```

## Controls

| Key | Action     |
|-----|------------|
| R   | Restart    |
| Q   | Quit       |

Close the game window or press Ctrl+C in the terminal to exit.

## Project Structure

```
snake/
├── main.py                  # Game loop, rendering, scoring
├── agent/
│   ├── agent.py             # DQN agent + replay memory
│   ├── neural_net.py        # PyTorch neural network definition
│   └── model/
│       └── snake_model_v1.pt   # Pre-trained or auto-saved weights
├── pyproject.toml           # Project metadata & dependencies
├── uv.lock                  # Lockfile (uv)
├── .python-version          # Python version pin
├── best_score.txt           # Persistent high score
├── README.md
└── LICENSE
```

## License

[MIT](LICENSE)
